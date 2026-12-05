import os
import json
from dotenv import load_dotenv
from groq import Groq
load_dotenv()  

'''
read each task from file - run along with base prompt - grade - save

- running the dataset (inputs by actual user)
- for each task in dataset -
    -request Groq with base prompt and the task
    -get result
    -add Grading (hard coded) which is grading how well the results were based on given prompt
    -store the task, result and it's grade
next would be to tweaking prompt and testing with grade again
'''
client = Groq(
    api_key=os.environ.get("GROQ_API_KEY"),
)
with open('output.txt','r') as reader:
    dataset = json.load(reader)
result = []

for each_task in dataset:
    # run the eval - ask Groq for result with base prompt
    chat_completion = client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": f"Please solve the following task: {each_task['task']}",
            }
        ],
        model="openai/gpt-oss-120b",
    )
    # add a grade - save
    result.append({'task':each_task['task'],'output':chat_completion.choices[0].message.content,'grade':10})
for i in result:
    print(f'{i} \n')