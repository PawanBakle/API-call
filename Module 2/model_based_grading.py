import os
import json
from dotenv import load_dotenv
from groq import Groq
load_dotenv() 

'''
Model-based grading means using an LLM to judge another model's output against defined criteria
evulation could be comparing - prompts/prompt's responses/correctness of the response

'''

client = Groq(
    api_key=os.environ.get("GROQ_API_KEY"),
)

with open('output.txt','r') as reader:
    dataset = json.load(reader)

def run_prompt(task):

    # send ai server with message's content
    chat_completion = client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": f"Please solve the following task: {task['task']}", # passing only the value
            }
        ],
        model="openai/gpt-oss-120b",
    )
    return chat_completion.choices[0].message.content

def grade_model_output(task,output):
    eval_prompt = f"""
    You are an expert code reviewer. Evaluate this AI-generated solution.
    
    Task: {task["task"]}
    Solution: {output}
    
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
                "content": f"{eval_prompt}", # prompt to the grader model
            }
        ],
        model="openai/gpt-oss-120b",
    )
    # since return statement is expecting json only
    try:
        result = json.loads(chat_completion.choices[0].message.content)
        return result
    except json.JSONDecodeError:
        raise ValueError(f'Malformed result,expecting JSON got {type(chat_completion.choices[0].message.content)}')


def run_test_case(task):
    # run the task, run the grader - 
    model_result = run_prompt(task) # ex- {'task':'write code for xyz'}
    try:
        grading = grade_model_output(task,model_result)
    except ValueError as e:
        return f'error raised {e}'
    return {
        'task':task['task'],
        # 'model_result':model_result,
        'output_grade':grading,
        
    }
    

def run_dataset(dataset):
    # run each test case from dataset
    results = []
    for each_user_task in dataset:
        # type - dict
        result = run_test_case(each_user_task)

        results.append(result)
    return results

data = run_dataset(dataset)
for each in data:
    print(f'\n {each} \n')
