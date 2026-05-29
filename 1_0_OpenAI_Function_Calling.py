import requests
import json
from openai import OpenAI

endpoint = "https://ai-demo-foundry-resource.openai.azure.com/openai/v1/"
deployment_name = "gpt-5.4-mini"
api_key = ""

client = OpenAI(
    api_key=api_key,
    base_url=endpoint
)
# ********* Step 1: Create a function to get the weather *********
def get_weather(latitude, longitude):
    response = requests.get(
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={latitude}&longitude={longitude}"
        f"&current=temperature_2m,wind_speed_10m"
        f"&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m"
    )
    data = response.json()
    return data['current']['temperature_2m']

# ********* Step 2: Define the tool schema *********
get_weather_schema = {
    "type": "function",
    "name": "get_weather",
    "description": "Get current temperature for provided coordinates in celsius.",
    "parameters": {
        "type": "object",
        "properties": {
            "latitude": {"type": "number"},
            "longitude": {"type": "number"}
        },
        "required": ["latitude", "longitude"],
        "additionalProperties": False
    },
    "strict": True
}

# ********* Step 3: First call — model decides to call the function *********
response = client.responses.create(
    model=deployment_name,
    input=[{"role": "user", "content": "What's the best clothing based on weather in Paris today?"}],
    tools=[get_weather_schema]
)

# ********* Step 4: Direct index access instead of next() *********
tool_call = response.output[0]         # ← direct [0] index access

print("Function called :", tool_call.name)
args = json.loads(tool_call.arguments)
print("Arguments       :", args)

# ********* Step 5: Execute the actual function *********
result = get_weather(args["latitude"], args["longitude"])
print("Temperature (°C):", result)

# ********* Step 6: Send result back using previous_response_id *********
response_2 = client.responses.create(
    model=deployment_name,
    previous_response_id=response.id,
    tools=[get_weather_schema],
    input=[{
        "type": "function_call_output",
        "call_id": tool_call.call_id,
        "output": str(result)
    }]
)

print("\nFinal Answer:")
print(response_2.output_text)
