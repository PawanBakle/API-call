import json
import os
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field

load_dotenv()

'''
sent 2 versions A, B TO see the difference between input tokens - and how to optimize. 
to - Send the model the smallest payload that still contains the facts it needs to answer correctly
The metric to optimize - input tokens
Verion A
{
  "temperature": 61,
  "unit": "F",
  "advisory": "Wind advisory",
  "station_id": "SF-042",
  "hourly_readings": [58, 59, 60, 61]
}

Version B
{
  "temperature": 61,
  "unit": "F",
  "advisory": "Wind advisory"
}


| Final request     | A   | B   |Change |
| Input tokens      | 238 | 211 | -27   |
| Completion tokens | 89  | 101 | +12   |
| Total tokens      | 327 | 312 | -15   |

'''

tool_funcs = [
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get current weather for a location",
        "parameters": {
          "type": "object",
          "properties": {
            "location": {
              "type": "string",
              "description": "City and state, e.g. Mumbai, MH"
            },
            "unit": {
              "type": "string",
              "enum": ["celsius", "fahrenheit"]
            }
          },
          "required": ["location"]
        }
      }
    }
  ]

'''
  "messages": [
    {
      "role": "system",
      "content": "You are a weather assistant. Respond to the user question and use tools if needed to answer the query."
    },
'''

client = Groq(
    api_key=os.environ.get("GROQ_API_KEY"),
)

def get_weather(location):
    return {
  "temperature": 61,
  "unit": "F",
  "advisory": "Wind advisory"
}

og_message = [
                       {
                        "role": "user",
                        "content": "What’s the temperature in Mumbai, and is there an active weather advisory?" 
                        },   
                        {
                        "role": "system",
                        "content": "You are a weather assistant. Respond to the user question and use tools if needed to answer the query."
                        }
        ]
while True:
    # run the first message
    response = client.chat.completions.create(
        model = "openai/gpt-oss-120b",
        messages = og_message,
        # response_format = {"type": "json_object"},
        tools = tool_funcs,
    )
    tool = response.choices[0].message.tool_calls 
    mesg = response.choices[0].message.content
    print(f' finish reason - {response.choices[0].finish_reason}')
    
    if response.choices[0].finish_reason != 'tool_calls':
        print(f'final message {mesg}')
        print(f"Prompt Tokens (Input) = {response.usage.prompt_tokens}")
        print(f"Completion Tokens (Output) = {response.usage.completion_tokens}")
        print(f"Total Tokens = {response.usage.total_tokens}")
        break
    else:
        # append the assistant's message (which contains the tool_calls request)
        og_message.append({
            "role": "assistant",
            "content": response.choices[0].message.content,
            "tool_calls": response.choices[0].message.tool_calls
        })
        for each_tool in tool:
            print(f' each tool sent \n {each_tool}')
            if each_tool.function.name == 'get_weather':
                locate = json.loads(each_tool.function.arguments)
                location = locate['location']
                result = get_weather(location)
                messaged = {
                            "role": "tool",
                            # must match the `id` from the assistant's `tool_calls`
                            "tool_call_id": each_tool.id,
                            "name": "get_weather",
                            "content": json.dumps(result) # response should be in string
                            }

                print(f'returned by {result}')
        og_message.append(messaged)


