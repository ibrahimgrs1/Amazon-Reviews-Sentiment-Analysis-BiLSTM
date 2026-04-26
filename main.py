import pandas as pd
import numpy as np
import re
from gensim.models import Word2Vec
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional, GlobalMaxPool1D
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

file_path = r"C:\Users\Asus\Desktop\LTSM-Project\archive (1)\Cell_Phones_and_Accessories_5.json"

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return text.strip()

def puani_ikiliye_cevir(puan):
    return 1 if puan > 3 else 0

df = pd.read_json(file_path, lines=True)

df['sentiment'] = df['overall'].apply(puani_ikiliye_cevir)
cleaned_text = [clean_text(w) for w in df["reviewText"]]
y = np.array(df["sentiment"])

sentence_list = [s.split() for s in cleaned_text]
w2v_model = Word2Vec(sentences=sentence_list, vector_size=100, window=5, min_count=2, sg=0)

max_words = 25000
max_len = 128

tokenizer = Tokenizer(num_words=max_words)
tokenizer.fit_on_texts(cleaned_text)
sequences = tokenizer.texts_to_sequences(cleaned_text)
X = pad_sequences(sequences, maxlen=max_len)

word_index = tokenizer.word_index
vocab_size = min(max_words, len(word_index) + 1)
embedding_matrix = np.zeros((vocab_size, 100))

for word, i in word_index.items():
    if i < max_words and word in w2v_model.wv:
        embedding_matrix[i] = w2v_model.wv[word]

model = Sequential([
    Embedding(vocab_size, 100, weights=[embedding_matrix], trainable=False),
    Bidirectional(LSTM(128, return_sequences=True, dropout=0.2)),
    GlobalMaxPool1D(),
    Dense(64, activation='relu'),
    Dropout(0.4),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

callbacks = [
    EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
    ModelCheckpoint('best_sentiment_model.keras', save_best_only=True)
]

history = model.fit(X, y, epochs=10, batch_size=256, validation_split=0.1, callbacks=callbacks)

def model_test(yorum):
    p = clean_text(yorum)
    s = tokenizer.texts_to_sequences([p])
    pd_seq = pad_sequences(s, maxlen=max_len)
    t = model.predict(pd_seq)[0][0]
    durum = "Pozitif" if t > 0.5 else "Negatif"
    print(f"Sonuç: {durum} (Güven: %{t*100:.2f})")

model_test("I've been using this phone for a week and it's absolutely brilliant!")
model_test("Screen quality is okay but the battery dies in 2 hours. Waste of money.")