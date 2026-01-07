from flask import Flask, request, jsonify
from sentence_transformers import SentenceTransformer, util
import subprocess
import json
import os
import sys
from collections import Counter

app = Flask(__name__)

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# We must run run_inference.py from inside the BitNet folder
BITNET_DIR = os.path.join(BASE_DIR, "BitNet")
INFERENCE_SCRIPT = "run_inference.py"
MODEL_PATH = "/tmp/models/bitnet_b1_58-large/bitnet_b1_58-large/ggml-model-i2_s.gguf"
DATASET_PATH = os.path.join(BASE_DIR, "dataset.json")

# --- CHECKS ---
if not os.path.exists(os.path.join(BITNET_DIR, INFERENCE_SCRIPT)):
    print(f"❌ CRITICAL: Script not found at {os.path.join(BITNET_DIR, INFERENCE_SCRIPT)}")
    sys.exit(1)

print(f"✅ Server Ready. Mode: Calling run_inference.py directly.")
print("⏳ Loading Embedding Model...")
embedder = SentenceTransformer('all-MiniLM-L6-v2')
with open(DATASET_PATH, 'r') as f:
    dataset = json.load(f)
corpus_texts = [item['text'] for item in dataset]
corpus_embeddings = embedder.encode(corpus_texts, convert_to_tensor=True)

# --- LOGIC CORE ---
def get_decision_logic(user_query, mode, tool_filter):
    print(f"\n📨 PROCESSING: Mode=[{mode}] Query=['{user_query}']")

    # 1. RAG SEARCH
    query_embedding = embedder.encode(user_query, convert_to_tensor=True)
    hits = util.semantic_search(query_embedding, corpus_embeddings, top_k=5)[0]

    # 2. SHORTCUT: MAJORITY VOTING
    if mode == 'router':
        top_tools = [dataset[hits[i]['corpus_id']]['tool'] for i in range(min(3, len(hits)))]
        vote_counts = Counter(top_tools)
        winner, count = vote_counts.most_common(1)[0]
        if count >= 2:
            print(f"⚡ FAST PATH: Majority vote ({count}/3) says '{winner}'")
            return {"tool": winner}

    # 3. BUILD PROMPT
    prompt_context = ""
    example_count = 0
    for hit in hits:
        if example_count >= 3: break
        d = dataset[hit['corpus_id']]
        if mode == 'router':
            prompt_context += f"Example {example_count+1}:\nUser: {d['text']}\nTool: {d['tool']}\n\n"
            example_count += 1
        elif mode == 'extractor' and d['tool'] == tool_filter:
            params = d.get('parameters', 'N/A')
            prompt_context += f"Example {example_count+1}:\nUser: {d['text']}\nParameters: {params}\n\n"
            example_count += 1

    next_num = example_count + 1
    target_label = "Tool:" if mode == 'router' else "Parameters:"
    final_prompt = f"Instruction: Identify the correct output.\n{prompt_context}Example {next_num}:\nUser: {user_query}\n{target_label}"

    # 4. RUN YOUR SCRIPT DIRECTLY
    # This matches your exact manual command
    cmd = [
        "python3", INFERENCE_SCRIPT,
        "-m", MODEL_PATH,
        "-n", "40",
        "-p", final_prompt
    ]
    
    print("\n" + "="*40)
    print(f"🚀 CALLING run_inference.py...")
    print("="*40)

    try:
        # We set cwd=BITNET_DIR so it finds the 'build' folder correctly
        result = subprocess.run(
            cmd, 
            cwd=BITNET_DIR,
            capture_output=True, 
            text=True, 
            encoding='utf-8',
            errors='ignore'
        )
        full_log = result.stdout + result.stderr
        
        # Print a snippet to verify it worked
        print(f"📄 Output Length: {len(full_log)} chars")

        # 5. PARSE OUTPUT
        answer = "Unknown"
        marker = f"Example {next_num}:"
        
        # Same logic as before to find the answer in the noise
        if marker in full_log:
            after_marker = full_log.split(marker, 1)[1]
            if target_label in after_marker:
                answer_chunk = after_marker.split(target_label, 1)[1]
                # Stop at the first newline
                answer = answer_chunk.strip().split('\n')[0]
        
        answer = answer.strip(' "')
        print(f"🎯 PARSED ANSWER: '{answer}'")

        if mode == 'router':
            return {"tool": answer}
        else:
            return {"result": answer}
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return {"error": str(e)}

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    return jsonify(get_decision_logic(
        data.get('query'), 
        data.get('mode', 'router'), 
        data.get('tool_filter', None)
    ))

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)