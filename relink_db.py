import chromadb

# Path to your NEW production folder
path = "/Users/ajay/Documents/tagoreProject/HealthXGpt_1/chroma_db"
client = chromadb.PersistentClient(path=path)

# This 're-links' the data.
# It creates the metadata entry for the files already in the folder.
collection = client.get_or_create_collection(name="statpearls_medical")

print(f"✅ Collection re-linked!")
print(f"📊 Current document count: {collection.count()}")