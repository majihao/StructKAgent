import spacy
import json 
import re

import nltk
from nltk.tokenize import sent_tokenize

nltk.download('punkt_tab')
    
def paragraph(text:str):
    
    paragraphs = text.split('\n\n')
    return paragraphs



def split_sentences_nltk(text):
    sentences = sent_tokenize(text)
    return sentences

def contains_any_word_with_regex(sentence, word_set):
    # 使用正则表达式的 \b 边界匹配来确保匹配的是完整单词
    for word in word_set:
        pattern = r'\b{}\b'.format(re.escape(word))
        if re.search(pattern, sentence, re.IGNORECASE):
            return True
    return False

def NER(sentence:str):
    
    nlp = spacy.load("en_core_web_sm")

# 示例句子列表
    sentences = [sentence]

# 优化配置：禁用不需要的管道组件 + 多线程
    with nlp.disable_pipes("tagger", "parser", "ner"):
        docs = list(nlp.pipe(sentences, n_process=2, batch_size=50))  # 批量处理加速

# 生成关键词集合列表（过滤空格并小写）
        keyword_sets=[]
        for doc in docs:     
            keyword_sets.extend([token.text.lower() for token in doc if not token.is_space])
        keyword_sets = list(set(keyword_sets)) 
         
               
    return keyword_sets 



def NER_Sentence(text:str):
   
    sentences=split_sentences_nltk(text)
    nlp=spacy.load("en_core_web_sm")
     
    entity=[]
    for texti in sentences:    
        
        doc=nlp(texti)  
        entity.append(doc.ents)
 
    return entity,sentences

def NER_chunk(test:str):
   
    entities_list,split_sentences=NER_Sentence(test)
    chunk_lists=[0]
    
    chars_to_check = ['he','she','it','this' ,'that']
    word_set = set(chars_to_check)
    
    for i in range(len(entities_list)):    
        
        if i == chunk_lists[-1]:

            size=0

            for j in range(i+1,len(entities_list)):
                    #判断有没有相同实体
                try:
                    if bool(set(entities_list[i]) & set(entities_list[j])):
                        size+=1

                    else:
                    
                        sentencej=split_sentences[j]
                        if contains_any_word_with_regex(sentencej, word_set):
                            size+=1
                        else:
                            chunk_lists.append(j)
                            break

                except TypeError:
                    sentencej=split_sentences[j]
                    if contains_any_word_with_regex(sentencej, word_set):
                        size+=1
                    else:
                        chunk_lists.append(j)
                        break
     
   # for i in range(len(entity)):    
   #     
   #     if i == chunk_lists[-1]:

   #         size=0

   #         for j in range(i+1,len(entity)):
   #             sentencej=sentences[j]

   #             if contains_any_word_with_regex(sentencej, word_set):
   #                 
   #                 size+=1
   #             else:
   #                 chunk_lists.append(j)
   #                 break
                
        else:
            
            continue

    chunk_lists.append(len(split_sentences))
    return(chunk_lists)        


def Chunk_text(test:str):
    
    chunk_list=NER_chunk(test)
    entities,sentences=NER_Sentence(test)
    chunk_text=[]

    for i in range(len(chunk_list)):
        str=''
        if i < len(chunk_list)-1:
            for j in range(chunk_list[i],chunk_list[i+1]):
                str+=sentences[j]+" "
            chunk_text.append(str)
    
    return chunk_text









text = "Jack is basketball. This is a test sentence.\n\n Another one here! Is this working?"



print(paragraph(text))




