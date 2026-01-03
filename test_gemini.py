import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# 1. Load the secret .env file
load_dotenv()

# 2. Check if the key was loaded
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    print("Error: GOOGLE_API_KEY not found. Did you create the .env file?")
else:
    print("API Key found! Connecting to Gemini...")

# 3. Initialize the Gemini Model
# "gemini-2.5-flash" standard text model
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# 4. Send a test message
try:
    response = llm.invoke("Hello Gemini! Explain in one sentence what 'Asset Management' is.")
    print("\nSUCCESS! Here is the response:")
    print("-" * 50)
    print(response.content)
    print("-" * 50)
except Exception as e:
    print(f"Error connecting to Gemini: {e}")