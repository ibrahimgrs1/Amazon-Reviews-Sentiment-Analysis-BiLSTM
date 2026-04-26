📱 Amazon Reviews Sentiment Analysis with Bi-LSTM & Word2Vec
This repository features a high-performance Deep Learning model designed to classify the sentiment (Positive/Negative) of approximately 194,000 Amazon cell phone accessory reviews. The system leverages Word2Vec for semantic word embeddings and Bidirectional LSTM (Long Short-Term Memory) networks to capture complex contextual relationships in text.

🎯 Key Performance Metrics
The model achieves state-of-the-art results for this dataset:

Validation Accuracy: ~92.00%

Validation Loss: 0.20

Prediction Confidence: High reliability with scores often reaching >99% for clear positive samples and <0.2% for negative samples.

🏗️ Technical Architecture
The model's success is rooted in several key engineering decisions:

Word2Vec (Transfer Learning): Instead of random initialization, I used 100-dimensional Word2Vec embeddings trained on the entire dataset. This allows the model to understand semantic similarities (e.g., "phone" and "device") before training starts.

Bidirectional LSTM: By processing sequences in both forward and backward directions, the model captures the full context of a sentence. This is crucial for understanding nuances like "not good" vs "good, but not great."

Global Max Pooling: This layer extracts the most significant features (the strongest emotional signals) from the LSTM outputs, condensing the information for the final classification.

Regularization & Optimization: Utilized Dropout (0.4) and EarlyStopping to prevent overfitting, ensuring the model generalizes well to unseen data.

🛠️ Tech Stack
Language: Python 3.x

Deep Learning: TensorFlow / Keras

NLP: Gensim (Word2Vec), Regex

Data Handling: Pandas, NumPy

Visualization: Matplotlib

🚀 Installation & Usage
1. Clone the Repository
Bash
git clone https://github.com/ibrahimgrs1/Amazon-Reviews-Sentiment-Analysis-BiLSTM.git
cd Amazon-Reviews-Sentiment-Analysis-BiLSTM
2. Install Requirements
Bash
pip install -r requirements.txt
3. Run the Analysis
Python
# To train and test the model
python main.py
📈 Future Enhancements
Transformer Integration: Comparing performance with pre-trained models like BERT or RoBERTa.

Web Interface: Developing a Streamlit or Flask API for real-time sentiment testing.

Multi-class Classification: Expanding beyond binary sentiment to predict 1-5 star ratings.

Author: İbrahim Çinğay

3rd-year Computer Engineering Student at Muğla Sıtkı Koçman University.
