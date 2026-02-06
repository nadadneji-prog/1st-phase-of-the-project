"""
================================================================================
                    SKINCARE CHATBOT WITH NLP - DERMAi
================================================================================

PROJECT OVERVIEW:
This chatbot helps people with skincare questions using Natural Language
Processing (NLP) and Machine Learning.
Created by Nada Neji, the project uses a dataset of skincare to train and the dataset has 3 major columns: the query, the category and the sub-category.
"""

# ================================================================================
# STEP 1: Installing required packages
# ================================================================================
"""

- nltk: Natural Language Toolkit - for text processing
- pandas: For reading and organizing data (like Excel for Python)
- scikit-learn: Machine learning library for training the chatbot
- numpy: For mathematical operations
- ssl: For secure internet downloads (built-in)
"""

print("=" * 80)
print("STEP 1: IMPORTING REQUIRED PACKAGES")
print("=" * 80)
print("Loading Python libraries needed for the chatbot...\n")

import nltk
import pandas as pd
import numpy as np
import ssl
import pickle

# Import specific NLP tools from NLTK
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag

# Import machine learning tools from scikit-learn
from sklearn.feature_extraction.text import TfidfVectorizer  # Converts text to numbers
from sklearn.model_selection import train_test_split  # Splits data for testing
from sklearn.naive_bayes import MultinomialNB  # The classifier algorithm
from sklearn.metrics import accuracy_score  # Measures accuracy

print("✓ All packages imported successfully!\n")

# ================================================================================
# STEP 2: Only relatable to my Mac
# ================================================================================
"""
Certificate verification issue 
"""

print("=" * 80)
print("STEP 2: FIXING SSL CERTIFICATE ISSUES")
print("=" * 80)
print("Configuring secure downloads for NLTK data...\n")

try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    # This means SSL is already working fine
    pass
else:
    # Apply the fix for SSL certificate verification
    ssl._create_default_https_context = _create_unverified_https_context

print("✓ SSL configuration complete!\n")

# ================================================================================
# STEP 3: donwloading NLTK packages
# ================================================================================
"""

What is downloaded in this section :
- punkt & punkt_tab: For tokenization (breaking text into words)
- stopwords: List of common English words to filter out
- averaged_perceptron_tagger: For identifying parts of speech
- wordnet: English dictionary for lemmatization
- omw-1.4: Additional language data
"""

print("=" * 80)
print("STEP 3: DOWNLOADING NLTK LANGUAGE DATA")
print("=" * 80)
print("Downloading language models (this happens only once)...\n")

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

print("✓ All NLTK data downloaded successfully!\n")

# ================================================================================
# STEP 4: loading the skincare dataset provided in the same folder
# ================================================================================


print("=" * 80)
print("STEP 4: LOADING THE SKINCARE DATASET")
print("=" * 80)
print("Reading skincare questions from CSV file...\n")

# Read the CSV file into a pandas DataFrame
df = pd.read_csv('skincare_dataset.csv')

# Display information about the dataset
print(f"✓ Dataset loaded successfully!")
print(f"  → Total number of questions: {len(df)}")
print(f"  → Original categories: {df['category'].nunique()}")
print()

# ================================================================================
# STEP 5: manipulating categories for a better understanding and thus accuracy
# ================================================================================



print("=" * 80)
print("STEP 5: SIMPLIFYING CATEGORIES")
print("=" * 80)
print("Grouping similar skin concerns together for better learning...\n")


def simplify_category(category):

    category = str(category).lower()

    # Group all acne-related categories
    if 'acne' in category or 'pimple' in category:
        return 'acne'

    # Group dry skin categories
    elif 'dry' in category or 'flaky' in category:
        return 'dry_skin'

    # Group oily skin categories
    elif 'oily' in category:
        return 'oily_skin'

    # Combination skin (oily and dry areas)
    elif 'combination' in category:
        return 'combination_skin'

    # Sensitive or reactive skin
    elif 'sensitive' in category:
        return 'sensitive_skin'

    # Medical skin conditions
    elif 'eczema' in category or 'psoriasis' in category:
        return 'skin_conditions'

    # Dark spots and uneven skin tone
    elif 'hyperpigmentation' in category or 'dark' in category or 'spot' in category:
        return 'hyperpigmentation'

    # Anti-aging and wrinkles
    elif 'aging' in category or 'wrinkle' in category:
        return 'anti_aging'

    # Redness and rosacea
    elif 'rosacea' in category or 'redness' in category:
        return 'redness'

    # Product recommendations
    elif 'product' in category or 'ingredient' in category:
        return 'product_advice'

    # Skincare routine questions
    elif 'routine' in category:
        return 'routine_advice'

    # Everything else
    else:
        return 'general_skincare'


# Apply the simplification function to create a new column
df['simplified_category'] = df['category'].apply(simplify_category)

# Show the results
print(f"✓ Categories simplified successfully!")
print(f"  → Reduced from {df['category'].nunique()} to {df['simplified_category'].nunique()} categories")
print()
print("How many questions per category:")
print(df['simplified_category'].value_counts())
print()

# ================================================================================
# STEP 6: Defining the nlp functions
# ================================================================================
"""As requested this step works on 5 nlp major functions which are: 
1. Tokenization
    2. Stopword Removal
    3. POS Tagging
    4. Lemmatization
    5. Stemming
"""

print("=" * 80)
print("STEP 6: SETTING UP NLP TECHNIQUES")
print("=" * 80)
print("Creating functions to process text using NLP...\n")


def show_nlp_techniques(text):


    print(f"Original Query: '{text}'")
    print("-" * 80)

    # ────────────────────────────────────────────────────────────────
    # TECHNIQUE 1: TOKENIZATION
    # ────────────────────────────────────────────────────────────────
    # Breaks the sentence into individual words
    tokens = word_tokenize(text)
    print(f"1. TOKENIZATION (splitting into words):")
    print(f"   {tokens}")

    # ────────────────────────────────────────────────────────────────
    # TECHNIQUE 2: STOPWORD REMOVAL
    # ────────────────────────────────────────────────────────────────
    # Removes common words that don't add meaning
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [word for word in tokens
                       if word.lower() not in stop_words and word.isalpha()]
    print(f"\n2. STOPWORD REMOVAL (removing 'the', 'is', 'a', etc.):")
    print(f"   {filtered_tokens}")

    # ────────────────────────────────────────────────────────────────
    # TECHNIQUE 3: POS TAGGING
    # ────────────────────────────────────────────────────────────────
    # Labels each word as noun, verb, adjective, etc.
    pos_tags = pos_tag(tokens)
    print(f"\n3. POS TAGGING (identifying word types):")
    print(f"   {pos_tags[:6]}...")  # Show first 6 for clarity

    # ────────────────────────────────────────────────────────────────
    # TECHNIQUE 4: LEMMATIZATION
    # ────────────────────────────────────────────────────────────────
    # Converts words to dictionary base form (intelligent)
    lemmatizer = WordNetLemmatizer()
    lemmatized = [lemmatizer.lemmatize(word.lower()) for word in filtered_tokens]
    print(f"\n4. LEMMATIZATION (converting to base form):")
    print(f"   {lemmatized}")

    # ────────────────────────────────────────────────────────────────
    # TECHNIQUE 5: STEMMING
    # ────────────────────────────────────────────────────────────────
    # Cuts words to root form (fast but less accurate)
    stemmer = PorterStemmer()
    stemmed = [stemmer.stem(word.lower()) for word in filtered_tokens]
    print(f"\n5. STEMMING (cutting to word root):")
    print(f"   {stemmed}")

    print()
    return lemmatized


def preprocess_text(text):


    # Step 1: Convert to lowercase and tokenize
    tokens = word_tokenize(str(text).lower())

    # Step 2: Remove stopwords and keep only alphabetic words
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens
              if word not in stop_words and word.isalpha()]

    # Step 3: Lemmatize each word
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    # Step 4: Join words back into a single string
    return ' '.join(tokens)


print("✓ NLP functions created successfully!\n")

# ================================================================================
# STEP 7: Preprocessing the enitre dataset
# ================================================================================


print("=" * 80)
print("STEP 7: PREPROCESSING ALL QUESTIONS IN DATASET")
print("=" * 80)
print("Applying NLP techniques to all 191 questions...\n")

# Apply preprocessing to each query and store in new column
df['processed_text'] = df['query'].apply(preprocess_text)

print("✓ All questions preprocessed!\n")

# Show examples of before and after
print("EXAMPLES OF TEXT PREPROCESSING:")
print("-" * 80)
for i in range(3):
    print(f"\nExample {i + 1}:")
    print(f"  Original:  {df['query'].iloc[i]}")
    print(f"  Processed: {df['processed_text'].iloc[i]}")
    print(f"  Category:  {df['simplified_category'].iloc[i]}")
print()
# ================================================================================
# STEP 8: NLP demonstration
# ================================================================================



print("=" * 80)
print("STEP 8: INTERACTIVE NLP DEMONSTRATION")
print("=" * 80)
print("\n💬 Ask your questions, your NLP is now ready!")
print("\nTYPE any skincare question and see the 5 techniques in action")
print("Type 'quit', 'exit', or 'bye' to end the demonstration.\n")
print("=" * 80)
print()

# Main interactive loop
while True:
    # Get user input
    user_question = input("Enter your question: ").strip()

    # Check if user wants to exit
    if user_question.lower() in ['quit', 'exit', 'bye', 'q', 'stop']:
        print("\n" + "=" * 80)
        print("Thank you for exploring NLP techniques!")
        print("You've learned: Tokenization, Stopword Removal, POS Tagging,")
        print("               Lemmatization, and Stemming")
        print("=" * 80)
        print("\n✅ NLP Demonstration Complete! 🎉\n")
        break

    # Skip empty input
    if not user_question:
        print("⚠️  Please enter some text.\n")
        continue

    # Show all NLP techniques on the user's question
    print("\n" + "=" * 80)
    show_nlp_techniques(user_question)
    print("=" * 80)
    print()
