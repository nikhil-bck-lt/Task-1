import pandas as pd
import string
import numpy as np
import tensorflow 
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Embedding, Dense
#Import the dataset and clean the text from a csv file
df = pd.read_csv('data.csv')
df['low_quest'] = df['question'].str.lower()
df['low_answer'] = df['answer'].str.lower()

def remove_punctuation(text):
    punct = string.punctuation
    return text.translate(str.maketrans('', '', punct))

df['clean_quest'] = df['low_quest'].apply(lambda x:remove_punctuation(x))
df['clean_answer'] = df['low_answer'].apply(lambda x:remove_punctuation(x))
df.drop(columns=['Unnamed: 0','question','answer','low_quest','low_answer'], inplace=True)
print(df.head())

input_texts = df['clean_quest'].tolist()
target_texts = df['clean_answer'].tolist()

#load glove embeddings
def load_glove_embeddings(glove_file_path):
    embeddings_index = {}
    with open(glove_file_path, encoding='utf8') as f:
        for line in f:
            values = line.split()
            word = values[0]
            vector = np.asarray(values[1:], dtype='float32')
            embeddings_index[word] = vector
    return embeddings_index

# glove_embeddings = load_glove_embeddings("C:\Users\nikhi\Cantilever\Task 1\dolma_300_2024_1.2M.100.txt")
glove_embeddings = load_glove_embeddings("C:/Users/nikhi/Cantilever/Task 1/dolma_300_2024_1.2M.100_combined.txt")




tokenizer = Tokenizer(oov_token="<OOV>")
tokenizer.fit_on_texts(input_texts + target_texts)

input_sequences = tokenizer.texts_to_sequences(input_texts)
target_sequences = tokenizer.texts_to_sequences(target_texts)

max_input_len = max(len(seq) for seq in input_sequences)
max_target_len = max(len(seq) for seq in target_sequences)

input_padded = pad_sequences(input_sequences, maxlen=max_input_len, padding='post')
target_padded = pad_sequences(target_sequences, maxlen=max_target_len, padding='post')


embedding_dim = 100
vocab_size = len(tokenizer.word_index) + 1

embedding_matrix = np.zeros((vocab_size, embedding_dim))
for word, i in tokenizer.word_index.items():
    embedding_vector = glove_embeddings.get(word)
    if embedding_vector is not None:
        embedding_matrix[i] = embedding_vector



# Encoder
encoder_inputs = Input(shape=(None,))
encoder_emb = Embedding(vocab_size, embedding_dim, weights=[embedding_matrix], trainable=False)(encoder_inputs)
encoder_lstm, state_h, state_c = LSTM(256, return_state=True)(encoder_emb)
encoder_states = [state_h, state_c]

# Decoder
decoder_inputs = Input(shape=(None,))
decoder_emb = Embedding(vocab_size, embedding_dim, weights=[embedding_matrix], trainable=False)(decoder_inputs)
decoder_lstm = LSTM(256, return_sequences=True, return_state=True)
decoder_outputs, _, _ = decoder_lstm(decoder_emb, initial_state=encoder_states)
decoder_dense = Dense(vocab_size, activation='softmax')
decoder_outputs = decoder_dense(decoder_outputs)

# Model
model = Model([encoder_inputs, decoder_inputs], decoder_outputs)
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')


decoder_input_data = target_padded[:, :-1]
decoder_output_data = target_padded[:, 1:]
decoder_output_data = np.expand_dims(decoder_output_data, -1)

model.fit([input_padded, decoder_input_data], decoder_output_data, batch_size=64, epochs=50, validation_split=0.2)

model.save("chatbot_model.h5")
import pickle
with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)