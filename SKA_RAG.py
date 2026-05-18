import torch
import transformers
import json
import re

import random
from transformers import AutoTokenizer,pipeline,AutoModelForCausalLM
from sklearn.metrics import recall_score 

from typing import Optional, List, Mapping, Any
from  llama_index.core.llms  import CustomLLM,LLMMetadata,CompletionResponse,CompletionResponseGen
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import SummaryIndex,get_response_synthesizer,SimpleDirectoryReader,Document,VectorStoreIndex,Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.retrievers import VectorIndexRetriever

from tqdm import tqdm
from NER import Chunk_text,NER_Sentence,paragraph

from Agent_Retriever_new  import  AgentNet
from ApplyAgent  import run2

llm_model_path="/data0/shared_resources/models/Qwen3"

#embedings_mmodel_path=""

embedings_mmodel_path="/data0/models/embeddingmodels/bge-base-en"
device="cuda:1"

class ChatGML(CustomLLM):
    context_window: int = 8129
    model_name: str = "Llama3.1"
    tokenizers: object = None 
    models: object = None 

    def __init__(self, model_path, context_window,device):
        # 初始化基类
        super().__init__()
        # 加载模型和分词器
        self.tokenizers = AutoTokenizer.from_pretrained(model_path)
        self.models = AutoModelForCausalLM.from_pretrained(model_path,torch_dtype='auto',device_map=device) 
        self.context_window=context_window

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
                context_window=self.context_window,
                model_name=self.model_name,
            )
        
    def complete(self, query_str: str, **kwargs: Any) -> CompletionResponse:
        prompt = query_str
        messages = [
    		{"role": "user", "content": prompt}
			]
        text = self.tokenizers.apply_chat_template(
    		messages,
    		tokenize=False,
    		add_generation_prompt=True,
    		enable_thinking=True # Switches between thinking and non-thinking modes. Default is True.
			)
        model_inputs = self.tokenizers([text], return_tensors="pt").to(self.models.device)

		# conduct text completion
        generated_ids = self.models.generate(
    		**model_inputs,
    		max_new_tokens=32768
			)
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

		# parsing thinking content
        try:
    		# rindex finding 151668 (</think>)
            index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError:
            index = 0
        thinking_content = self.tokenizers.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
        content = self.tokenizers.decode(output_ids[index:], skip_special_tokens=True).strip("\n")


        return CompletionResponse(text=content) # CompletionResponse是用于包装模型生成的响应的类，它返回一个CompletionResponse对象，该对象封装了生成的文本

    def stream_complete(
        self, prompt: str, **kwargs: Any
        ) -> CompletionResponseGen:
        raise NotImplementedError()
        
    def chat(self, query_str: str, **kwargs: Any):
        prompt = query_str
        messages = [
    		{"role": "user", "content": prompt}
			]
        text = self.tokenizers.apply_chat_template(
    		messages,
    		tokenize=False,
    		add_generation_prompt=True,
    		enable_thinking=True # Switches between thinking and non-thinking modes. Default is True.
			)
        model_inputs = self.tokenizers([text], return_tensors="pt").to(self.models.device)

		# conduct text completion
        generated_ids = self.models.generate(
    		**model_inputs,
    		max_new_tokens=32768
			)
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

		# parsing thinking content
        try:
    		# rindex finding 151668 (</think>)
            index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError:
            index = 0
        
        thinking_content = self.tokenizers.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
        content = self.tokenizers.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
        print(content)
		#print("thinking content:", thinking_content)
		#print("content:", content)
        return content

       
       
      
      
class RAG_model():

    def __init__(self):
        super().__init__()

        self.llm_model=ChatGML(model_path=llm_model_path,
                     context_window=8129,
                     device=device)


        embedings_model=HuggingFaceEmbedding(embedings_mmodel_path,device="cuda:0")
        
        Settings.llm=self.llm_model
        Settings.embed_model=embedings_model
  
        self.agent = AgentNet(num_features=768, hidden_units=768, num_out_classes=1, dropout=0.5, num_steps=32, num_agents=4, reduce='mean', node_readout=True, use_step_readout_lin=False).to('cpu')
        state_dict = torch.load("./Model/model/Saved_Model2/best_model.pth",
                        map_location='cpu')

        self.agent.load_state_dict(state_dict)
        self.agent.to("cuda:0")

        self.device=device

    def main(self,prompt,chunk):

        nodes=[]
             
            

        documents = [Document(text=t,metadata={"id": i}) for i,t in enumerate(chunk)]

            
        index_file=VectorStoreIndex.from_documents(documents)
        response_synthesizer = get_response_synthesizer(
                    response_mode="tree_summarize",
                )

        retriever = VectorIndexRetriever(
                    index=index_file,
                    similarity_top_k=3,
                    response_synthesizer=response_synthesizer
                    )

        re_node=retriever.retrieve(prompt)
            #response = response_synthesizer.synthesize(
            #    prompt, 
            #    nodes=re_node,
            #    additional_source_nodes= []
            # )
            
        in_content,nodes_id=self.id_text_list(re_node,len(chunk))   
            
        response=self.llm_model.chat("Content:\n"+in_content+'Please answer this question based on the above content:\n'+'prompt')    
                    
        return response,nodes_id
        
    def llamaindexRe_RAG(self,prompt,chunk):
            
        nodes=[]
        documents = [Document(text=t,metadata={"id": i}) for i,t in enumerate(chunk)]
        index_file=VectorStoreIndex.from_documents(documents)
        response_synthesizer = get_response_synthesizer(
                    response_mode="tree_summarize",
                )
        retriever = VectorIndexRetriever(
                    index=index_file,
                    similarity_top_k=2,
                    response_synthesizer=response_synthesizer
                    )

        re_node=retriever.retrieve(prompt)
            #response = response_synthesizer.synthesize(
            #    prompt, 
            #    nodes=re_node,
            #    additional_source_nodes= []
            # ) 
        in_content,nodes_id=self.id_text_list(re_node,len(chunk))   
            
        response=self.FGenerate(in_content,prompt)   
                    
        return response,nodes_id
        
    def Agent_RAG(self,emb,query_emb,prompt,chunk,conects):
        
        pre=run2(query_emb,emb,conects,self.agent,3,self.device)
             
        indices = [index for index, value in enumerate(pre) if value == 1] 
        in_content=''
        for i in indices:
            in_content=in_content+chunk[i]+'\n'
        response=self.FGenerate(in_content,prompt)        

        return response,pre        
 
    def id_text_list(self,nodes,lenth):  
        in_content=''
        label=[0] *lenth
        for node in nodes:
                in_content=in_content+node.node.text+'\n' 
                i=node.node.metadata['id']
                label[i]=1
            
        return in_content,label   
        
    def self_ask(self,prompt,chunk):
            
        initask=llm.self_initask(Query)
            
        llm.self_roundask(Query,initask+" "+llm.RAG(Content,initask)+".")


        return 0 
           
      
    def FGenerate(self,context,query):
                        
                   
        text2=f"""
                Answer the question based ONLY on the provided context. Follow these rules:  
                1. If the answer isn't in the context, say "I don't know"  
                2. Keep answers concise (1-4 words)  
                3. Never add external knowledge 

                Example:
                content:
                May name is LuXun.
                Please answer the Query based on above content:
                Query: What you name?
                Answer: LuXun                    
                
                content                 
                In which year was The Love Route released? 2009.
                In which year was Engal Aasan released? 1915.
                Please answer the Query based on above content:
                Query: Which film came out first, The Love Route or Engal Aasan?
                Answer: Engal Aasan
                
                content                 
                Which is the world's seventh-largest country? India.
                In this contry, which genus of moth contains only one species? Mimeusemia ceylonica.
                Please answer the Query based on above content:
                Query: Which genus of moth in the world's seventh-largest country contains only one species?
                Answer: Mimeusemia ceylonica
    
                Please imitate the above pattern:
                content:
                {context}
                Please answer the Query based on above content:
                Query: {query}
                Answer:"""  
       
        response=self.llm_model.chat(text2)
        pattern = r"Answer:(.+)\n"      
        match = re.search(pattern, response) 
        if match:
            answer = match.group(1).strip()
            print("answer:")            
            print(answer)
            return answer
        else:
            result = response.replace("Answer: ", "")
            print(result)
            return result

    def Ask_Need(self,query):
        
        text2=f"""Please ask questions about the query according to the following pattern:
            1: Ask only questions according to the format:
            2: Ask questions about the relevant information required in the query

            Example:
            Query: Who is Rhescuporis I (Odrysian)'s paternal grandfather?
            Please ask the questions you need if you want to answer this question!!!!
            Ask_Need:  Who is Rhescuporis I (Odrysian)'s paternal grandfather?

            Query: Which magazine was started first Arthur's Magazine or First for Women?
            Please ask the questions you need if you want to answer this question!!!!
            Ask_Need:  Which year was  Arthur's Magazine started? Which year was  First for Women started?

            Query: What nationality is the director of film Wedding Night In Paradise (1950 Film)?
            Please ask the questions you need if you want to answer this question!!!!
            Ask_Need:  Who is the director of film Wedding Night In Paradise (1950 Film)?  What nationality is the director of film Wedding Night In Paradise (1950 Film)?

            Query: Which genus of moth in the world's seventh-largest country contains only one species?
            Please ask the questions you need if you want to answer this question!!!!
            Ask_Need:  Which is the world's seventh-largest country?  In this contry, which genus of moth contains only one species?

            Please answer:
            Query: {query}
            Please ask the questions you need if you want to answer this question!!!!
            Ask_Need: """

        response=self.llm_model.chat(text2)
        after_ask_need = response.split("Ask_Need:", 1)[1].strip()
        questions = re.findall(r'[^?]+\?', after_ask_need )

        # 去除首尾空白
        questions = [q.strip() for q in questions]
        return questions

    def Ask_Need_RAG(self,query,chunk):
        
        question_list=self.Ask_Need(query)
          
        content=""
        
        final_idx=[0]*len(chunk)
        
        anwser=""
        for question in question_list:
            
            question1=anwser+" "+question  
            response,idx=self.llamaindexRe_RAG(question1,chunk)
            anwser=anwser+response+" "
                               
            content=content+question+" "+response+"\n"
            final_idx = [x | y for x, y in zip(final_idx, idx)]            

        finalresponse=self.FGenerate(content,query)

        return finalresponse,final_idx      
        
   
def calculate_f1_em(pred_answer, true_answer):
        # 预处理：统一小写、分词、去停用词等（根据任务需求调整）
        pred_tokens = set(pred_answer.lower().split())
        true_tokens = set(true_answer.lower().split())
        
        # 计算共同词数
        common_tokens = pred_tokens & true_tokens
        num_common = len(common_tokens)
        num_pred = len(pred_tokens)
        num_true = len(true_tokens)
        
        # 计算 Precision 和 Recall
        precision = num_common / num_pred if num_pred > 0 else 0
        recall = num_common / num_true if num_true > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        # 计算 EM
        em = 1 if pred_answer.strip() == true_answer.strip() else 0
        
        return f1, em
           
            
def contains_word_split(sentence, word):
        words_in_sentence = set(word.lower() for word in sentence.split())
        return word.lower() in words_in_sentence

def Trivi_data():
        
        RAGmodel=RAG_model()

        with open('/chunk_RAG2/2WikiMultihopQA/Relation/train_data15.json', 'r') as file:
        # 读取并解析 JSON 内容
            data = json.load(file)
        
        recall_s=[]
        
        wrong=0
        right=0
        f1=[]
        em=[]   
      
        for i in tqdm(range(0,1000)):
        #for i in  tqdm(range(1000)): 

            datai=data[i]
            try: 
                #response,pre_id=RAGmodel.Agent_RAG(datai['emb'],datai['query_emb'],datai['query'],datai['chunk'],datai['conects'])
                response,pre_id=RAGmodel.Ask_Need_RAG(datai['query'],datai['chunk'])

            except RuntimeError:
                continue
            #generated_text = response.response
            print(datai["label"])
            print(pre_id) 
              
            recall_s.append(recall_score(datai["label"], pre_id, pos_label=1))
            generated_text=response  
            # if datai["value"] in generated_text:  
            if contains_word_split(generated_text,datai["value"]):

                right+=1
                
            else:
                wrong+=1
            
            if1,iem=calculate_f1_em(generated_text,datai['value'])  
                       
            f1.append(if1)   
            em.append(iem) 
            
        recall_average=sum(recall_s)/len(recall_s)    
        f1_average=sum(f1)/len(f1)
        em_average=sum(em)/len(em)   
        
        return right,wrong,recall_average,f1_average,em_average


print(Trivi_data())



