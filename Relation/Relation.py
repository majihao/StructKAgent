import json 
import re
import torch
import heapq

from transformers import AutoModel
from transformers import AutoTokenizer
from sklearn.metrics import recall_score 

from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from NER import split_sentences_nltk,NER_chunk,Chunk_text

import argparse
from tqdm import tqdm


parser=argparse.ArgumentParser()
parser.add_argument("--emb_path", type=str, default="/md0/home/majihao/chunk_RAG/bge-base-en")
parser.add_argument("--device",type=str,default="cuda:1")

parser.add_argument("--llm_path", type=str, default="/data0/shared_resources/models/DeepSeek-R1-Distill-Llama-8B")

args = parser.parse_args()

# 假设您已经有一个文档集合和对应的文本表示
cosine_similarity = torch.nn.CosineSimilarity(dim=0)

    
def paragraph(text:str):
    paragraphs = re.split(r'\n\s*\n', text.strip())
    return paragraphs

class Relation_struct():
    def __init__(self,
        
            embed_model_path=args.emb_path,
            device=args.device,
  
            model_path=args.llm_path
                 ):
        super().__init__()
        
        self.device=device
        self.tokenizer = AutoTokenizer.from_pretrained(embed_model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(embed_model_path, trust_remote_code=True).to(args.device)
            
        self.model.eval()
         

    def Emb(self,text):
        inputs1 =self.tokenizer(
                text,
                padding=True,
                truncation=True,
                return_tensors='pt',
                max_length=512
                ).to(self.device)       
        outputs1 = self.model(**inputs1)
        embedding1= outputs1.last_hidden_state.mean(dim=1)
        embedding1=embedding1.squeeze()

        return embedding1
   
 
    def cosine_soce(self,text1,text2):
        inputs1 =self.tokenizer(
                text1,
                padding=True,
                truncation=True,
                return_tensors='pt',
                max_length=512
                ).to(self.device)       
        outputs1 = self.model(**inputs1)
        embedding1= outputs1.last_hidden_state.mean(dim=1)
        embedding1=embedding1.squeeze()
        inputs2 = self.tokenizer(
                text2,
                padding=True,
                truncation=True,
                return_tensors='pt',
                max_length=512
                ).to(self.device)       
        outputs2 = self.model(**inputs2)
        embedding2= outputs2.last_hidden_state.mean(dim=1)
        embedding2=embedding2.squeeze()
        score=cosine_similarity(embedding1, embedding2).item()
    
        return score
    
    
    
    def paragraph_Emb(self,text:str):
        jsonlist=[]
        paragraphs = re.split(r'\n\s*\n', text.strip())
        
        for i in range(len(paragraphs)):
            temp={}
        
            temp["num"]=i
            temp["text"]=paragraphs[i]
            inputs = self.tokenizer(
                paragraphs[i],
                padding=True,
                truncation=True,
                return_tensors='pt',
                max_length=512
                ).to(self.device)       
        
            outputs = self.model(**inputs)
       
            embedding= outputs.last_hidden_state.mean(dim=1)
            temp["emb"]=embedding.squeeze()
            jsonlist.append(temp)

        return jsonlist

    
    def Top_k(self,jsonlist,query,n):
    
        scores=[]
        input =self.tokenizer(
            query,
            padding=True,
            truncation=True,
            return_tensors='pt',
            max_length=512
            ).to(self.device)       
        output = self.model(**input)
        embedding=output.last_hidden_state.mean(dim=1)
        embedding=embedding.squeeze()

        for temp in jsonlist:

            sore=cosine_similarity(embedding, temp['emb'])
            scores.append(sore.item())
    
        largest_n = heapq.nlargest(n, enumerate(scores), key=lambda x: x[1])

    # 提取索引和值
        largest_n_indices = [index for index, value in largest_n]
        largest_n_values = [value for index, value in largest_n]

        return scores,largest_n_indices

    def Net_struct(self,jsonlist,query,index_list):
    
        chunk_list=[]
        for i in index_list:
            paras=jsonlist[i]
        #sentence=split_sentences_nltk[paras["text"]]
            chunk=Chunk_text(paras["text"])
            chunk_list.extend(chunk)
    
        chunk_list.insert(0,query)

        scoretemp=[]

        for i in range(len(chunk_list)):
            for j in range(i + 1, len(chunk_list)):
                score=self.cosine_soce(chunk_list[i],chunk_list[j])
                scoretemp.append([i,j,score])

        print(scoretemp)
        return chunk_list,scoretemp
    
    def output(self,text,top_n):
        
        pareJson=self.paragraph_Emb(text)
        para_score_list,top_k_index=self.Top_k(pareJson,question,top_n)

        chunk_list,chunk_net=self.Net_struct(pareJson,question,top_k_index)
        
        return chunk_list,chunk_list



RA=Relation_struct()

datapath="/Hotpot/data_hotpot.json"
with open(datapath, 'r') as file:
    # 读取并解析 JSON 内容
    f = json.load(file)

recall=[]
for i in tqdm(range(10000,11000)):
     
    datai=f[i] 
    score=[]
    question_emb=RA.Emb(datai['question'])         
    for texti in datai['chunk']: 
        
        score.append(RA.cosine_soce(datai['question'],texti))   
       
    largest_n = heapq.nlargest(2, enumerate(score), key=lambda x: x[1])
    largest_n_indices = [index for index, value in largest_n]
    
    per_lable=[0]*len(datai['chunk'])
    
    for j in largest_n_indices:
        per_lable[j]=1   
   
    rec=recall_score(datai["label"], per_lable, pos_label=1)

    recall.append(rec)

recall_average=sum(recall)/len(recall)
print(recall_average)    
 
#datapath="/md0/home/majihao/chunk_RAG/TeiariQA/data_triviel.json"

#with open(datapath, 'r') as file:
#    # 读取并解析 JSON 内容
#    f = json.load(file)


#data=f[1]
# 打印解析后的数据

#print(data.keys())


#text=data["text"]
#question=data["question"]
#value=data["value"]


#RA=Relation_struct()

#a=RA.paragraph_Emb(text)
#print(a)
#b,c=RA.Top_k(a,question,5)
#print(b)
#print(c)
#d=RA.Net_struct(a,question,c)
#print(d)


#c,d=RA.output(text,5)
#a=RA.paragraph(text)
#b,c=RA.Top_k(a,question,value,5)
#d=RA.Net_struct(a,question,c)



