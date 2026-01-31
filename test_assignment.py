import requests
import time

BASE_URL = "http://127.0.0.1:8000"

def test_start_process():
    print(f"\n[INFO] Testing /start_process endpoint...")
    payload = {
        "url": "https://stovekraft.com/pigeon/airfryer/",
        "chunk_size": 1000,
        "chunk_overlap": 200
    }
    try:
        # This might take a few seconds as it scrapes and embeds
        response = requests.post(f"{BASE_URL}/start_process", json=payload)
        response.raise_for_status()
        data = response.json()
        print(f"[SUCCESS] Process started successfully!")
        print(f"Response: {data}")
    except requests.exceptions.HTTPError as err:
        print(f"[ERROR] Process start failed: {err}")
        print(f"Details: {response.text}")

def test_ask_question(question):
    print(f"\n[INFO] Testing /ask endpoint with question: '{question}'...")
    payload = {"question": question}
    try:
        response = requests.post(f"{BASE_URL}/ask", json=payload)
        response.raise_for_status()
        data = response.json()
        print(f"[SUCCESS] Answer received:")
        print(f"Q: {data['question']}")
        print(f"A: {data['answer']}")
    except requests.exceptions.HTTPError as err:
        print(f"[ERROR] Ask failed: {err}")
        print(f"Details: {response.text}")

if __name__ == "__main__":
    # 1. Start indexing
    test_start_process()
    
    # 2. Ask a question
    # Give a small pause to ensure FS operations settle if any (though API response should imply completion)
    time.sleep(1)
    
    test_ask_question("What color is the Healthifry Digital Air fryer?")
    test_ask_question("List the preset menu functions.")
    test_ask_question("What is the contact number for service related queries?")
