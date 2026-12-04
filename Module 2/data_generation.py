
# message, model, 

import os
import json
from dotenv import load_dotenv
from groq import Groq
load_dotenv() 
print(os.environ.get("GROQ_API_KEY"))   

# create a client object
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
dataset = json.loads(content)
print(dataset)
# print(f'convert - {value}' )
print(f"Finish Reason = {chat_completion.choices[0].finish_reason}")
with open('output.txt',"w") as f:
    json.dump(dataset,f,indent=2)
