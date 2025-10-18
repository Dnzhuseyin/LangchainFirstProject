from dotenv import load_dotenv
from langchain.chains.summarize.map_reduce_prompt import prompt_template
from langchain.chains.summarize.refine_prompts import prompt_template
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from fastapi import FastAPI
from langserve import add_routes

load_dotenv()

model = ChatOpenAI(model="gpt-4o", temperature=0.1)

"""
messages = [
    SystemMessage(content="Translate the following from English to Spanish"),
    HumanMessage(content="Hi")
]
"""
system_template = "Translate the following from {language} :"
prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", system_template),
        ("user","{text}")
    ]
)

parser = StrOutputParser()
chain = prompt_template | model | parser

if __name__ == "__main__":
    print(chain.invoke({"language" : "italian", "text" : "Hi"}))