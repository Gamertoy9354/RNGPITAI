import sys
import re

file_path = r"c:\Users\PC\Desktop\RNGPITAI-main\RNGPITAI-main\app.py"
with open(file_path, 'r', encoding='utf-8') as f:
    content = f.read()

# Remove all existing [RAG] Retrieved lines and the loop following them
# This is a bit complex, let's just do a clean replace of the base line
base_line = '        context_chunks = retrieve_context(user_message, top_k=3)'
replacement = base_line + """
        print(f"[RAG] Retrieved {len(context_chunks)} relevant chunks")
        for i, chunk in enumerate(context_chunks):
            print(f"  > Chunk {i+1} ({len(chunk)} chars): {chunk[:150].replace('\\n', ' ')}...")"""

# First, remove the specific block if it exists (roughly)
# We'll just replace the whole mess with the clean version
clean_pattern = r'        context_chunks = retrieve_context\(user_message, top_k=3\)(\n\s*print\(f"\[RAG\] Retrieved.*?\n\s*for i, chunk in enumerate\(context_chunks\):\n\s*print\(f"  > Chunk.*?\.\.\."\))+'
content = re.sub(clean_pattern, replacement, content)

# Also catch the one we missed or the ones that are duplicates
content = content.replace(base_line + replacement[len(base_line):] + replacement[len(base_line):], replacement)

with open(file_path, 'w', encoding='utf-8') as f:
    f.write(content)
