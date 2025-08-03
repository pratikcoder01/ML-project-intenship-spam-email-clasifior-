import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from sklearn.preprocessing import LabelEncoder
from nltk.corpus import stopwords
import string
from nltk.stem.porter import PorterStemmer
from wordcloud import WordCloud  
from collections import Counter  
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.naive_bayes import GaussianNB,MultinomialNB,BernoulliNB
from sklearn.metrics import accuracy_score,confusion_matrix,precision_score
from sklearn.naive_bayes import GaussianNB,MultinomialNB,BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import (RandomForestClassifier,AdaBoostClassifier,BaggingClassifier,ExtraTreesClassifier,GradientBoostingClassifier,StackingClassifier)
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score,precision_score,confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
import os
import pickle
tfidf = TfidfVectorizer()

# Read CSV
df = pd.read_csv("spam.csv", encoding='latin-1')
print(df)

# Drop unused columns
df.drop(columns=['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'], inplace=True)
print(df.sample(5))

# Rename columns after checking content
print("Rename Columns")
df.rename(columns={'v1': 'Target', 'v2': 'Text'}, inplace=True)
print(df.sample(5))

# Encode Labels
print("Refilling the Data in Column = Target")
print(df['Target'].unique())

encoder = LabelEncoder()
df['Target'] = encoder.fit_transform(df['Target'])
print(df.head(5))

# Check for nulls
print("\nCheck for null values or missing values")
print(df.isnull().sum())

# Check for duplicates
print("\nCheck for duplicate values")
print(df.duplicated().sum())

# Drop duplicates and assign back
print("\nRemove duplicate values")
df = df.drop_duplicates(keep='first')
print(df.head())

# Target distribution
print("\nReading Target Data")
print(df['Target'].value_counts())

# Dataset shape
print("\nShape of Dataset")
print(df['Target'].shape)
print(df.shape)

# Pie Chart
plt.pie(df['Target'].value_counts(), labels=['ham', 'spam'], autopct='%1.1f%%', colors=['blue', 'red'])
plt.legend()
plt.title("Pie Chart of Target Variable")
plt.axis('equal')
######plt.show()

# nltk.download('punkt')  # Uncomment this if running for the first time

# Feature Engineering
df['num_characters'] = df['Text'].apply(len)
print(df['num_characters'])

df['word_list'] = df['Text'].apply(lambda x: nltk.word_tokenize(x))
print(df.head())

# Remove extra space in column name
df['word_count'] = df['word_list'].apply(len)
print(df.head())

df['Sent_list'] = df['Text'].apply(lambda x: nltk.sent_tokenize(x))
df['Sent_count'] = df['Sent_list'].apply(len)
print(df.head())

# Summary
print(df[['Text', 'num_characters', 'word_list', 'word_count', 'Sent_list', 'Sent_count']].describe())

# Ham Analysis
print("\nAnalysis for ham Data")
print(df[df['Target'] == 0][['Text', 'num_characters', 'word_count', 'Sent_count']].describe())

# Spam Analysis
print("\nAnalysis for spam Data")
print(df[df['Target'] == 1][['Text', 'num_characters', 'word_count', 'Sent_count']].describe())

# Visualization
sns.set_style("whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Characters Distribution
sns.histplot(df[df['Target'] == 0], x='num_characters', bins=50, color='blue', label='Ham', kde=True, ax=axes[0])
sns.histplot(df[df['Target'] == 1], x='num_characters', bins=50, color='red', label='Spam', kde=True, ax=axes[0])
axes[0].set_title('Characters Count Distribution')
axes[0].set_xlabel('Number of Characters')
axes[0].set_ylabel('Frequency')
axes[0].legend()

# Word Count Distribution
sns.histplot(df[df['Target'] == 0], x='word_count', bins=50, color='grey', label='Ham', kde=True, ax=axes[1])
sns.histplot(df[df['Target'] == 1], x='word_count', bins=50, color='red', label='Spam', kde=True, ax=axes[1])
axes[1].set_title('Word Count Distribution')
axes[1].set_xlabel('Number of Words')
axes[1].set_ylabel('Frequency')
axes[1].legend()

# Sentence Count Distribution
sns.histplot(df[df['Target'] == 0], x='Sent_count', bins=50, color='yellow', label='Ham', kde=True, ax=axes[2])
sns.histplot(df[df['Target'] == 1], x='Sent_count', bins=50, color='red', label='Spam', kde=True, ax=axes[2])
axes[2].set_title('Sentence Count Distribution')
axes[2].set_xlabel('Number of Sentences')
axes[2].set_ylabel('Frequency')
axes[2].legend()

plt.tight_layout()
######plt.show()

sns.pairplot(df, hue='Target')
######plt.show()

numeric_df = df[['Target','num_characters', 'word_count', 'Sent_count']]
plt.figure(figsize=(10, 6))
sns.heatmap(numeric_df.corr(), annot=True, cmap='seismic') 

#bwr, seismic ,PiYg, coolwarm , PrGn ,RdBu
plt.title("Correlation Heatmap {numeric features}")
#####plt.show()

#data processing
def transform_text(text):

    #print()
    print(text)
    text = text.lower()
    print(f"Lowercase: {text}")

    text = nltk.word_tokenize(text)
    print(f"Tokenized: {text}")

    ##print()
    y=[]
    for i in text:
        if i .isalnum():
            y.append(i)
    print(f"Alphanumeric: {y}")

    ##print()       
    #nltk.download('stopwords') 
    #print(stopwords.words('english'))
    #print(string.punctuation)
    text = y[:]
    y.clear
    for i in text:
        if i not in stopwords.words('english'):
            y.append(i)
    print(f"Stopwords Removed: {y}")

    #print()
    text =y[:]
    ps = PorterStemmer()
    y.clear()
    for i in text :
        y.append(ps.stem(i))

    return " " .join(y)  

    #print()
transform_text("Hi Hello how are you @ ? !/Raj DRives a car . Mary loves eating pizza,")
#print(f"Final Output : {output}")
   
df['Transformed_Text'] = df['Text'].apply(transform_text)
print(df.describe())
print(df.info())

# WordCloud Fix
wc = WordCloud(width=500, height=500, min_font_size=1, background_color='white')

# Generate spam word cloud
spam_words = df[df['Target'] == 1]['Transformed_Text'].str.cat(sep=" ")
spam_wc = wc.generate(spam_words)

# Generate ham word cloud
ham_words = df[df['Target'] == 0]['Transformed_Text'].str.cat(sep=" ")
ham_wc = wc.generate(ham_words)

fig, axs = plt.subplots(1, 2, figsize=(12, 6))

axs[0].imshow(spam_wc, interpolation='bilinear')
axs[0].set_title('Spam Message Word Cloud')
axs[0].axis('off')

axs[1].imshow(ham_wc, interpolation='bilinear')
axs[1].set_title('Ham Message Word Cloud')
axs[1].axis('off')

plt.tight_layout()
#####plt.show()

spam_corpus = []
for msg in df[df['Target']==1]['Transformed_Text'].tolist():
    for words in msg.split():
        spam_corpus.append(words)

print(spam_corpus)
print()
print(len(spam_corpus))

ham_corpus = []
for msg in df[df['Target']==0]['Transformed_Text'].tolist():
    for words in msg.split():
        ham_corpus.append(words)

print(ham_corpus)
print()
print(len(ham_corpus))

print()
top_30_spam = Counter(spam_corpus).most_common(30)
df_top_spam = pd.DataFrame(top_30_spam, columns=['Word', 'Frequency'])

top_30_ham = Counter(ham_corpus).most_common(30)
df_top_ham = pd.DataFrame(top_30_ham, columns=['Word', 'Frequency'])

plt.figure(figsize=(12,6))
sns.barplot(x="Word", y="Frequency", data=df_top_spam, palette="viridis")
plt.xticks(rotation='vertical')
plt.title("Top 30 Spam Words in Corpus")
plt.tight_layout()
#####plt.show()

fig, axes = plt.subplots(1, 2, figsize=(18,6), sharey=True)
sns.barplot(x="Word", y="Frequency", data=df_top_spam, palette="viridis", ax=axes[0])
axes[0].set_title("Top 30 Spam Words in Corpus")
axes[0].tick_params(axis='x', rotation=90)

sns.barplot(x="Word", y="Frequency", data=df_top_ham, palette="magma", ax=axes[1])
axes[1].set_title("Top 30 Ham Words in Corpus")
axes[1].tick_params(axis='x', rotation=90)

plt.tight_layout()
#####plt.show()



cv = CountVectorizer()
x = cv.fit_transform(df['Transformed_Text']).toarray()
print()
print(f"Feature matrix : {x}")
print()
print(f"shape :{x.shape}")

print()
y = df['Target'].values
print(f"Target Labels : {y}")


x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=2)

# Initialize the classifiers
gnb = GaussianNB()
mnb = MultinomialNB()
bnb = BernoulliNB()

# GaussianNB
gnb.fit(x_train, y_train)
y_pred1 = gnb.predict(x_test)
print("\nGaussianNB")
print(f"Accuracy : {accuracy_score(y_test, y_pred1)}")
print(f"Confusion Matrix : \n{confusion_matrix(y_test, y_pred1)}")
print(f"Precision Score : {precision_score(y_test, y_pred1)}")
print()

# MultinomialNB
mnb.fit(x_train, y_train)
y_pred2 = mnb.predict(x_test)
print("\nMultinomialNB")
print(f"Accuracy : {accuracy_score(y_test, y_pred2)}")
print(f"Confusion Matrix : \n{confusion_matrix(y_test, y_pred2)}")
print(f"Precision Score : {precision_score(y_test, y_pred2)}")
print()

# BernoulliNB
bnb.fit(x_train, y_train)
y_pred3 = bnb.predict(x_test)
print("\nBernoulliNB")
print(f"Accuracy : {accuracy_score(y_test, y_pred3)}")
print(f"Confusion Matrix : \n{confusion_matrix(y_test, y_pred3)}")
print(f"Precision Score : {precision_score(y_test, y_pred3)}")
print()

tfidf = TfidfVectorizer()
X = tfidf.fit_transform(df["Transformed_Text"]).toarray()
y = df['Target'].values
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)

modles = {
    "GaussianNB": GaussianNB(),
    "MultinomialNB": MultinomialNB(),
    "BernoulliNB": BernoulliNB(),
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "SVC": SVC(),
    "DecisionTreeClassifier": DecisionTreeClassifier(),
    "KNeighborsClassifier": KNeighborsClassifier(),
    "RandomForestClassifier": RandomForestClassifier(n_estimators=100),
    "AdaBoostClassifier": AdaBoostClassifier(n_estimators=50),
    "ExtraTreesClassifier": ExtraTreesClassifier(n_estimators=100),
    "GradientBoostingClassifier": GradientBoostingClassifier()
}

performance_data = []

for name, model in modles.items():
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='binary')
    confusion_mtx = confusion_matrix(y_test, y_pred)

    print(f"\n{name}")
    print(f"Accuracy Score: {acc}")
    print(f"Precision Score: {prec}")
    print(f"Confusion Matrix:\n{confusion_mtx}")
    
    performance_data.append((name, acc, prec))

print()
print(performance_data)

stack = StackingClassifier(
    estimators=[('mnb', MultinomialNB()), ('lr', LogisticRegression(solver='liblinear'))],
    final_estimator=LogisticRegression()
)

stack.fit(x_train, y_train)
y_pred_stack = stack.predict(x_test)

acc_stack = accuracy_score(y_test, y_pred_stack)
prec_stack = precision_score(y_test, y_pred_stack, average='binary')
confusion_mtx_stack = confusion_matrix(y_test, y_pred_stack)

print("\nStackingClassifier")
print(f"Accuracy Score: {acc_stack}")
print(f"Precision Score: {prec_stack}")
print(f"Confusion Matrix:\n{confusion_mtx_stack}")


performance_data = pd.DataFrame(performance_data, columns=['Algorith', 'Accuracy', 'Precision'])

melted_df = pd.melt(performance_data, id_vars="Algorith", value_vars=['Accuracy', 'Precision'],
                    var_name='Metric', value_name='Score')

sns.catplot(x='Algorith', y='Score', hue='Metric', data=melted_df, kind='bar', height=6)

plt.xticks(rotation=45, ha='right')
plt.ylim(0.5, 1.05)
plt.title("Model Performance Comparison - Accuracy v/s Precision")
plt.tight_layout()
plt.show()


os.makedirs("models", exist_ok=True)
with open("models/stacking_model.pkl", "wb") as f:
    pickle.dump(tfidf,open("models/tfidf_vectorizer.pkl", "wb"))
    pickle.dump(stack, open("models/model.pkl", "wb"))
print("Models saved successfully in 'models' directory.")