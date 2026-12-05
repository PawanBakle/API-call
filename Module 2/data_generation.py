
# message, model, 

import os
import json
from dotenv import load_dotenv
from groq import Groq
load_dotenv() 
# create a client object
"""
creating an array of inputs/requests which actual user can send to AI - for specific use-case
if it's AWS assistant - user can ask AI for code, or json but if it's cook assistant - user can ask for cooking instruction - 
so to understand and tweak the answers to those prompts with base prompt. 
"""


client = Groq(
    api_key=os.environ.get("GROQ_API_KEY"),
)
prompt = """
Generate an evaluation dataset for a prompt evaluation. The dataset will be used to evaluate prompts that generate Python, JSON, or Regex specifically for AWS-related tasks. Generate an array of JSON objects, each representing task that requires Python, JSON, or a Regex to complete.

Example output:

[
  {
    "task": "Description of task",
  },
  ...additional
]


* Focus on tasks that can be solved by writing a single Python function, a single JSON object, or a single regex
* Focus on tasks that do not require writing much code

Please generate 3 objects.
"""

# send ai server with message's content
chat_completion = client.chat.completions.create(
    messages=[
        {
            "role": "user",
            "content": f"{prompt}",
        }

    ],
    model="openai/gpt-oss-120b",

)

# after getting the response - convert it to JSON? dump into a file
# print(f'answer type - {type(chat_completion.choices[0].message.content)}')
print(f'answer given - {chat_completion.choices[0].message.content}')
content = chat_completion.choices[0].message.content
print(type(content))
dataset = json.loads(content) # plain str - object
print(dataset)
# print(f'convert - {value}' )
print(f"Finish Reason = {chat_completion.choices[0].finish_reason}")
with open('output.txt',"w") as f:
    json.dump(dataset,f,indent=2) # write into file
