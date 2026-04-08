import xml.etree.ElementTree as ET
import json
import re
import gc

STACK_TRACE_PATTERNS = [
    r"Traceback \(most recent call last\)",
    r"Exception in thread",
    r"at [a-zA-Z]+\.[a-zA-Z]+\(",
    r"NameError|TypeError|ValueError|KeyError|AttributeError",
    r"NullPointerException|ClassCastException|ArrayIndexOutOfBoundsException",
    r"SyntaxError|IndentationError|ImportError|ModuleNotFoundError",
    r"Segmentation fault",
    r"error\[E\d+\]",
    r"cannot find symbol",
]

def contains_stack_trace(text):
    for pattern in STACK_TRACE_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return True
    return False

def clean_html(html_body):
    code_blocks = re.findall(r'<code>(.*?)</code>', html_body, re.DOTALL)
    pre_blocks = re.findall(r'<pre>(.*?)</pre>', html_body, re.DOTALL)
    clean_text = re.sub(r'<[^>]+>', ' ', html_body)
    clean_text = re.sub(r'&lt;', '<', clean_text)
    clean_text = re.sub(r'&gt;', '>', clean_text)
    clean_text = re.sub(r'&amp;', '&', clean_text)
    clean_text = re.sub(r'&quot;', '"', clean_text)
    clean_text = re.sub(r'\s+', ' ', clean_text).strip()
    error_content = '\n'.join(code_blocks + pre_blocks)
    return error_content, clean_text

def extract_pairs(xml_path, output_path, min_score=5):
    
    # ── PASS 1: Collect only question IDs we care about ──
    # Store minimal info — just ID and accepted_answer_id
    print("Pass 1: Finding relevant questions...")
    relevant_questions = {}
    count = 0
    
    for event, elem in ET.iterparse(xml_path, events=["end"]):
        if elem.tag != "row":
            elem.clear()
            continue
        
        post_type = elem.get("PostTypeId")
        
        if post_type == "1":
            tags = elem.get("Tags", "")
            relevant_tags = ["python", "java", "javascript", "c++", "rust", "go"]
            if not any(tag in tags for tag in relevant_tags):
                elem.clear()
                continue
            
            body = elem.get("Body", "")
            if not contains_stack_trace(body):
                elem.clear()
                continue
            
            accepted_answer_id = elem.get("AcceptedAnswerId")
            if not accepted_answer_id:
                elem.clear()
                continue
            
            post_id = elem.get("Id")
            # Store ONLY what we need — no body text yet
            relevant_questions[post_id] = {
                "accepted_answer_id": accepted_answer_id,
                "tags": tags,
                "body": body  # keep body for pair building
            }
            count += 1
            if count % 10000 == 0:
                print(f"  Found {count} relevant questions so far...")
        
        elem.clear()
    
    print(f"Pass 1 done. Found {len(relevant_questions)} relevant questions")
    gc.collect()  # Force garbage collection
    
    # Build a set of accepted answer IDs we need
    needed_answer_ids = {
        q["accepted_answer_id"] 
        for q in relevant_questions.values()
    }
    print(f"Looking for {len(needed_answer_ids)} specific answers in Pass 2...")
    
    # ── PASS 2: Collect only the answers we actually need ──
    print("Pass 2: Collecting accepted answers...")
    relevant_answers = {}
    count = 0
    
    for event, elem in ET.iterparse(xml_path, events=["end"]):
        if elem.tag != "row":
            elem.clear()
            continue
        
        post_type = elem.get("PostTypeId")
        
        if post_type == "2":
            post_id = elem.get("Id")
            if post_id in needed_answer_ids:
                score = int(elem.get("Score", 0))
                if score >= min_score:
                    relevant_answers[post_id] = {
                        "body": elem.get("Body", ""),
                        "score": score
                    }
                count += 1
                if count % 5000 == 0:
                    print(f"  Collected {count} answers so far...")
        
        elem.clear()
    
    print(f"Pass 2 done. Collected {len(relevant_answers)} answers")
    gc.collect()
    
    # ── BUILD PAIRS ──
    print("Building pairs...")
    pairs = []
    
    for q_id, question in relevant_questions.items():
        accepted_id = question["accepted_answer_id"]
        if accepted_id not in relevant_answers:
            continue
        
        answer = relevant_answers[accepted_id]
        error_block, question_text = clean_html(question["body"])
        _, explanation = clean_html(answer["body"])
        
        if not error_block or not explanation:
            continue
        if len(explanation) < 50 or len(explanation) > 2000:
            continue
        
        pairs.append({
            "input": f"{question_text}\n\nError:\n{error_block}",
            "output": explanation,
            "tags": question["tags"],
            "score": answer["score"]
        })
    
    print(f"Writing {len(pairs)} pairs...")
    with open(output_path, 'w', encoding='utf-8') as f:
        for pair in pairs:
            f.write(json.dumps(pair) + '\n')
    
    print(f"Done! Extracted {len(pairs)} pairs → {output_path}")

if __name__ == "__main__":
    extract_pairs(
        xml_path="Posts.xml",
        output_path="error_pairs.jsonl",
        min_score=5
    )