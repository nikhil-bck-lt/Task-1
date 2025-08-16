import numpy as np


def load_glove_embeddings(glove_file_path):
    print("Loading GloVe Embeddings...")
    embeddings_index = {}
    with open(glove_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            # Split the line into the word and the vector values
            values = line.split()
            word = values[0]
            # Convert the vector values to a NumPy array
            vector = np.asarray(values[1:], dtype='float32')
            embeddings_index[word] = vector
    print(f"Found {len(embeddings_index)} word vectors.")
    return embeddings_index

# --- Usage ---
# Path to your downloaded GloVe file
GLOVE_PATH = 'dolma_300_2024_1.2M.100_combined.txt' 
glove_embeddings = load_glove_embeddings(GLOVE_PATH)
for word, vector in list(glove_embeddings.items())[:5]:  # Display first 5 embeddings
    print(f"{word}: {vector[:5]}...")  # Print first 5