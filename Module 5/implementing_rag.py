

'''
- open the DOCUMENT
- split
- embed the split
- create vector db
- store the numbers to db, along with it's original chunk-text
- when user's query arrives - embed the query
- search for (user's embed, closest chunk to user's embedded number)
- return the relevant chunk

'''

import re
import json
import voyageai

with open('report.md','r') as reader:
    text = reader.read() # convert to str

def chunk_by_section(document_text):
    pattern = r"\n## "
    return re.split(pattern, document_text) # returns an array

# for each chunk of text, generate embedding
chunks = chunk_by_section(text)
client = voyageai.Client()
# embed the entire text
def generate_embedding(text, model="voyage-3-large", input_type="query"):
    result = client.embed([text], model=model, input_type=input_type)
    return result.embeddings[0]

embeddings = generate_embedding(text)
# create a vector DB store the embeddings
store = VectorIndex()

for embedding, chunk in zip(embeddings, chunks): # take embeddings and chunks to store both numbers, chunks
    store.add_vector(embedding, {"content": chunk})


# simulating an actual user's query
user_embedding = generate_embedding("What did the software engineering dept do last year?")

# search and return relevant chunk
results = store.search(user_embedding, 2)

for doc, distance in results:
    print(distance, "\n", doc["content"][0:200], "\n")


'''
this chunk is then used with main prompt and user's prompt before sending request to AI

'''