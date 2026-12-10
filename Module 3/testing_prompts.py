
import os
import json
from dotenv import load_dotenv
from groq import Groq
load_dotenv() 
'''
for each test case
    - i have to run the prompt
    - run the eval 
    - collect 'em together and return to the caller. the caller (run-eval) expects 
    single response which includes- user input/ eval / grade in a single dict.

'''

with open('input.txt','r') as reader:
    dataset = json.load(reader)

client = Groq(
    api_key=os.environ.get("GROQ_API_KEY"),
)

def run_prompt(task):
    prompt = '''
Generate only the requested Python function, JSON object, or regular expression. Do not include explanations, Markdown fences, or additional text. Follow any constraints stated in the task 
Example input

"Return a JSON object containing the AWS region and service name."

Example output
{
  "region": "ap-south-1",
  "service": "s3"
}
'''
    chat_completion = client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": f"{prompt} and here is the task - {task['task']}",
            }
        ],
        model="openai/gpt-oss-120b",
    )
    return chat_completion.choices[0].message.content

def run_eval(output, task):

    eval_prompt = f"""
    You are an expert code reviewer. Evaluate this AI-generated solution.
    
    Task: {task["task"]}
    Solution: {output}
    
    guidelines - 
    Provide your response in a structured JSON format:
    - "strengths": An array of 1-3 key strengths
    - "weaknesses": An array of 1-3 key areas for improvement  
    - "reasoning": A concise explanation of your assessment
    - "score": A number between 1-10
    
    """
    chat_completion = client.chat.completions.create(
    messages=[
        {
            "role": "user",
            "content": f"{eval_prompt}",
        }
    ],
    model="openai/gpt-oss-120b",
)

    try:
        result = json.loads(chat_completion.choices[0].message.content)
        return result
    except json.JSONDecodeError:
        raise ValueError(f'Malformed result,expecting JSON got {type(chat_completion.choices[0].message.content)}')



def run_test_case(task):
    prompt_result = run_prompt(task)
    try:
        prompt_eval = run_eval(prompt_result,task)
    except ValueError as e:
        raise f'error parsing the response while evaluating {e}'

    # extract the grade/score
    return {
        'task':f'{task["task"]}',
        'output':prompt_result, # what is the format here? 
        'grading':prompt_eval,
        'grading-score':prompt_eval['score']
    }


def eval(dataset):
    results = []
    for each_case in dataset:
        result = run_test_case(each_case)
        results.append(result)

    return results

evaluating = eval(dataset)
for ops in evaluating:
    print(f'\n\n {ops} \n')