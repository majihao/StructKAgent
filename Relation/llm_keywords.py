import json 
import re
import torch
import heapq

from transformers import AutoModel,AutoModelForCausalLM
from transformers import AutoTokenizer

from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import argparse
from tqdm import tqdm
import re

parser=argparse.ArgumentParser()
parser.add_argument("--emb_path", type=str, default="/chunk_RAG/bge-base-en")
parser.add_argument("--device",type=str,default="cuda:1")

parser.add_argument("--llm_path", type=str, default="/data0/shared_resources/models/Llama-3.1-8B-Instruct")

args = parser.parse_args()




class key_word_struct():
    def __init__(self,
        
            embed_model_path=args.emb_path,
            device=args.device,
  
            model_path=args.llm_path
                 ):
        super().__init__()
        
        self.device=device
        self.models = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).to(self.device)
        self.tokenizers =  AutoTokenizer.from_pretrained(model_path)
   
        self.models.eval()
    
    def chat(self, query_str: str):
        query_str_length = len(query_str)
        # only return newly generated tokens
        # 设置填充标记
        self.tokenizers.pad_token = self.tokenizers.eos_token
        # 对输入查询进行编码
        inputs = self.tokenizers(query_str, return_tensors="pt", padding=True, truncation=True, max_length=512).to(self.device)
        # 生成输出
        outputs = self.models.generate(**inputs, max_new_tokens=100, num_beams=1, do_sample=True, temperature=0.7, top_p=0.9,)
        # 解码并返回结果
        response = self.tokenizers.decode(outputs[0],skip_special_tokens=True)
        # text,_ = self.models.chat(self.tokenizers, query_str, history=[])
        return response # CompletionResponse是用于包装模型生成的响应的类，它返回一个CompletionResponse对象，该对象封装了生成的文本
    
    def key_word(self,query:str):

        text = f"""
                Example 1:
                Sentence: Barack Obama was born in Hawaii.
                Entities: Barack Obama, Hawaii
                
                Example 2:
                Sentence: Microsoft is based in Redmond.
                Entities: Microsoft, Redmond
                
                Example 3:
                Sentence: Elon Musk is the CEO of Tesla and lives in Texas.
                Entities: Elon Musk, Tesla, Texas
                
                Sentence: Majihao is from Chongqing.
                Entities: Majihao, Chongqing
                
                Example 4:
                Sentence: I love to play football with my friends.
                Entities: football, friends
                
                Example 5:
                Sentence: I am from New York and I live in Los Angeles.
                Entities: New York, Los Angeles
                
                Example 6:
                Sentence: I am from California and I live in Los Angeles.
                Entities: California, Los Angeles

                Example 7:
                Sentence: The capital of France is Paris.
                Entities: France, Paris
                
                Example 8:
                Sentence: Women's colleges in the Southern United States refers to undergraduate, bachelor's degree–granting institutions, often liberal arts colleges.
                Entities: Women's colleges, Southern United States, institutions, undergraduate, bachelor's degree–granting, liberal arts colleges

  
                Example 9:
                Sentence: {query}
                Entities:"""  
        
        response=self.chat(text)
        print(response) 
        
        pattern = r"Example 9:\s+Sentence: .+?\.\s+Entities: (.+)"
        
        match = re.search(pattern, response)

        if match:   
            entities = match.group(1).strip().split(", ")
            print(entities)
            return entities
              
        else:
            return [] 

#llm=key_word_struct()
#print(type("Women"))

#print(llm.key_word("Women's colleges in the Southern United States refers to undergraduate, bachelor's degree–granting institutions, often liberal arts colleges."))


  
