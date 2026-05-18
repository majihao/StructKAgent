import json
import re

from Relation import Relation_struct

from NER import split_sentences_nltk,NER_chunk,Chunk_text,NER_Sentence

from tqdm import tqdm
from llm_keywords import key_word_struct 
    
def paragraph(text:str):
    paragraphs = re.split(r'\n\s*\n', text.strip())
    return paragraphs

def contains_word_split(sentence, word):
    words_in_sentence = set(word.lower() for word in sentence.split())
    return word.lower() in words_in_sentence


devices="cuda:1"
RA=Relation_struct(device=devices)

llm=key_word_struct()


def sample2(chunk,query,value,label,RA):
    
    
    entities_list=[]    
    for chunki in chunk:
        entities_list.append(llm.key_word(chunki))  
    
    scoretemp=[]
    embtemp=[]
    query_emb=RA.Emb(query)

    for i in range(len(chunk)):

        score=RA.cosine_soce(chunk[i],query)
        scoretemp.append(score)

        emb=RA.Emb(chunk[i])
        emb=emb.tolist()
        embtemp.append(emb)
    
   

    train_dict={}
    conects=[]
   
    print(entities_list)
    print(len(entities_list))

    for i in range(len(entities_list)):
        for j in range(i+1,len(entities_list)):
            s=any(item in entities_list[i] for item in entities_list[j])
            if s==True:
                print([i,j])
                conects.append([i,j])
    
    for i in range(len(chunk)-1):
        conects.append([i,i+1])   
    
    train_dict["chunk"]=chunk
    train_dict["emb"]=embtemp
    train_dict["score"]=scoretemp
    train_dict["conects"]=conects
    
    train_dict["query"]=query
    train_dict["query_emb"]=query_emb.tolist()
    train_dict["label"]=label
    train_dict["value"]=value
     

    return train_dict      
    
       
        

def run(n):
     
    
    RA=Relation_struct()  
    datapath=f"/Hotpot/data_hotpot.json"
    
    train_data=[]
    with open(datapath, 'r') as file:
    # 读取并解析 JSON 内容
        f = json.load(file)
    

    for i in tqdm(range(n*2000,n*2000+2000)):

        data=f[i]
# 打印解析后的数据
        chunk=data["chunk"]
        question=data["question"]
        value=data["answer"]
        label=data["label"]  
 
        a=sample2(chunk,question,value,label,RA)
        
        train_data.append(a)

    #with open("train_data.json", "w", encoding="utf-8") as file:
    #    file.write(train_data)
        
    file_name = f"train_data{n}.json"
    with open(file_name, 'w', encoding="utf-8") as file:
        json.dump(train_data, file)    



    #paragraphs=paragraph(text)
    
    #right_sentence=''

    #for i,item in enumerate(paragraphs):
        
    #    if contains_word_split(item,value):

    #        right_sentence=right_sentence+item

    #return right_sentence

run(15)

#datapath="/TeiariQA/data_triviel.json"

#with open(datapath, 'r') as file:
    # 读取并解析 JSON 内容
#    f = json.load(file)


#data=f[1]
# 打印解析后的数据

#print(data.keys())


#text=data["text"]
#question=data["question"]
#value=data["value"]


#a=sample(text,question,value,3)
#print(a["chunk"],a["score"])
