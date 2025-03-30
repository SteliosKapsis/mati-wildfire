# This script file provides fundamental processsing operations on the Tempi data
# that were collected by utilizing the Streaming API of twitter.

# Import the required Python libraries.
import pandas as pd
import matplotlib.pyplot as plt
import string
from tqdm import tqdm
from collections import Counter
import spacy
import unicodedata
import seaborn as sns

# Use the following terminal command to download the greek corpus of spacy.
# python -m spacy download el_core_news_sm

# Load the Greek language model
nlp = spacy.load("el_core_news_sm")


def plot_daily_volume(daily_volume_df, day_min, day_max):
    # This function generates a plot of daily tweet volumes for a specified 
    # period, with validation.
    
    # Input Parameters:
    # - daily_volume_df (DataFrame): A DataFrame containing a 'date' column 
    #                                (timestamps of dates)  and a 'volume' 
    #                                column (corresponding daily volume).
    # - day_min (int): Starting day (1-indexed).
    # - day_max (int): Ending day (1-indexed).
    
    # The function ensures the provided day range is valid and plots the daily 
    # tweet volumes for the specified range.
    
    # Validate day_min and day_max
    total_days = len(daily_volume_df)
    if day_min < 1 or day_max > total_days or day_min > day_max:
        raise ValueError(
            f"Invalid day range: day_min={day_min}, day_max={day_max}. "
            f"Valid range is 1 to {total_days}, and day_min should not exceed day_max."
        )

    # Extract the subset of data based on the day range
    daily_volume_subset = daily_volume_df.iloc[day_min - 1:day_max]

    # Plot the daily volume of tweets since day zero
    figure, axes = plt.subplots(1, 1)
    
    # Set a dark background
    plt.style.use('dark_background')
    
    # Plot the data
    axes.plot(daily_volume_subset["volume"], color="red", alpha=0.8)
    
    # Add axes labels
    axes.set_xlabel('Time Since Accident', color='white')
    axes.set_ylabel('Daily Volume', color='white')
    
    # Add title to the figure
    axes.set_title("Daily Evolution of Tweets", color='white')
    
    # Add grid
    axes.grid(color='yellow', linestyle='--', linewidth=0.5, alpha=0.7)
    
    # Customize tick colors for dark background
    axes.tick_params(axis='x', colors='white')
    axes.tick_params(axis='y', colors='white')
    
    # Show the plot
    plt.show()
# =============================================================================
def plot_author_volume(tweets_df,day_min,day_max):
    # This function computes the volume of tweets per author for a given range 
    # of days and generates the corresponding histogram plot.
    
    # Input Parameters:
    # - tweets_df (DataFrame): A DataFrame containing:
    #                          - 'author_id': ID of the author.
    #                          - 'dates': Dates of the tweets (datetime format).
    # - day_min (int): The starting day (1-indexed) from the earliest date.
    # - day_max (int): The ending day (inclusive, 1-indexed).
    
    # Output Parameters:
    # - result_df (DataFrame): A DataFrame with columns:
    #                          - 'author_id': The unique author IDs.
    #                          - 'volume': The number of tweets per author in 
    #                             the given range.
    
    # Get the earliest and latest dates
    earliest_date = tweets_df["dates"].min()
    latest_date = tweets_df["dates"].max()
    
    # Total number of days in the dataset
    total_days = (latest_date - earliest_date).days + 1
    
    # Validate the specified range
    if day_min < 1 or day_max > total_days or day_min > day_max:
        raise ValueError(
            f"Invalid day range: day_min={day_min}, day_max={day_max}. "
            f"Valid range is from 1 to {total_days} days."
        )
    
    # Calculate the date range corresponding to day_min and day_max
    start_date = earliest_date + pd.Timedelta(days=day_min - 1)
    end_date = earliest_date + pd.Timedelta(days=day_max - 1)
    
    # Filter the dataset for the specified range of days
    filtered_data = tweets_df[(tweets_df["dates"] >= start_date) & 
                            (tweets_df["dates"] <= end_date)]
    
    # Group by author_id and count the tweets
    author_volume_df = filtered_data.groupby("author_id").size().reset_index(name="volume")
    
    # Sort by tweet volume in descending order
    author_volume_df = author_volume_df.sort_values(by="volume", ascending=False).reset_index(drop=True)
    
    # Isolate the volume of tweets per author
    author_volume = author_volume_df["volume"]

    # Generate the corresponding author volume range list.
    author_volume_bins = [v for v in range(min(author_volume),max(author_volume)+1)]

    # Set the largest k volumes of tweets to be represented in the frequency histogram
    low_k_volumes = 60
    # Set up a figure with a set of axes
    figure, axes = plt.subplots(1, 1)
    # Set a dark background
    plt.style.use('dark_background')
    # Generate the histogram
    axes.hist(author_volume, bins=author_volume_bins[:low_k_volumes], color="red", alpha=0.7)
    # Add axes labels
    axes.set_xlabel('Tweets Volume', color='white')
    axes.set_ylabel('Number of Authors', color='white')
    # Set the title string.
    title_string = f"Distribution of Authors per Number of Tweets from Day {day_min} to Day {day_max}"
    # Add title to the figure
    axes.set_title(title_string, color='white')
    # Add grid
    axes.grid(color='yellow', linestyle='--', linewidth=0.5, alpha=0.7)
    # Customize tick colors for dark background
    axes.tick_params(axis='x', colors='white')
    axes.tick_params(axis='y', colors='white')
    # Show the plot
    plt.show()
    
    return author_volume_df
# =============================================================================
def fill_missing_dates(daily_volume_df):
    # This function identifies missing dates in the dataset, adds them with 
    # zero volume, and reports the number of new dates added.

    # Input Parameters:
    # - daily_volume_df (DataFrame): A DataFrame containing:
    #                                - 'date': A column of timestamps 
    #                                          representing dates.
    #                                - 'volume': A column of volumes 
    #                                            corresponding to each date.

    # Output Parameters:
    # - updated_df (DataFrame): The updated DataFrame with all missing dates 
    #                           filled with zero volume.
    
    # Determine the range of dates
    earliest_date = daily_volume_df['dates'].min()
    latest_date = daily_volume_df['dates'].max()

    # Generate a complete date range from earliest to latest date
    complete_date_range = pd.date_range(start=earliest_date, end=latest_date, freq='D')

    # Create a DataFrame for the complete date range
    all_dates_df = pd.DataFrame({'dates': complete_date_range})

    # Merge with the existing DataFrame to identify missing dates
    # Ensure both columns are of the same type (datetime64[ns])
    daily_volume_df['dates'] = daily_volume_df['dates'].astype('datetime64[ns]')
    all_dates_df['dates'] = all_dates_df['dates'].astype('datetime64[ns]')

    updated_df = pd.merge(all_dates_df, daily_volume_df, on='dates', how='left')

    # Fill missing volumes with zero
    updated_df['volume'] = updated_df['volume'].fillna(0).astype(int)

    # Report the number of missing dates added
    new_dates_count = len(complete_date_range) - len(daily_volume_df)
    print(f"Number of missing dates added: {new_dates_count}")

    # Ensure the 'dates' column contains only the date component
    updated_df['dates'] = updated_df['dates'].dt.date

    return updated_df
# =============================================================================
def preprocess_text(text):
    # This function preprocesses a Pandas Series of text data by performing the 
    # following operations:
    # 1. Converts text to lowercase.
    # 2. Removes mentions (e.g., @username).
    # 3. Removes retweet indicators (e.g., 'RT').
    # 4. Removes links (e.g., http://example.com, www.example.com).
    # 5. Removes only the hashtag mark (#) but keeps the text following it.
    # 6. Replaces words containing punctuation with their non-punctuated versions.
    # 7. Removes ellipsis-like characters (e.g., …).
    # 8. Removes consecutive punctuation marks (e.g., !!!, ??).
    # 9. Removes single punctuation characters such as commas, colons, and hyphens.
    # 10. Removes emoticons and other symbols using Unicode ranges.
    # 11. Removes words with less than 4 characters.
    # 12. Collapses multiple spaces into one and trims leading or trailing spaces.
    
    # Input Parameters:
    # - text (pd.Series): Pandas Series containing the text to preprocess.
    
    # Output Parameters:
    # - pd.Series: Cleaned text.
    
    def remove_punctuation_from_words(line):
        # Splits the line into words and removes punctuation from each word
        words = line.split()
        # Remove punctuation from each word
        cleaned_words = [word.translate(str.maketrans("", "", string.punctuation)) for word in words]
        # Join the cleaned words back into a single string
        return " ".join(cleaned_words)
    
    # Convert text to lowercase
    text = text.str.lower()    
    # Remove mentions (@username)
    text = text.str.replace(r"@\w+", "", regex=True)  # Matches any word starting with '@'
    # Remove retweet indicators (e.g., RT)
    text = text.str.replace(r"\b(rt)\b", "", regex=True)  # Matches 'rt' as a whole word
    # Remove links (e.g., http://example.com or www.example.com)
    text = text.str.replace(r"http\S+|www\S+", "", regex=True)  # Matches URLs starting with http or www
    # Remove only the hashtag mark (#) but keep the text after it
    text = text.str.replace(r"#", "", regex=True)  # Matches the '#' character
    # Replace words containing punctuation with their non-punctuated version
    text = text.apply(remove_punctuation_from_words)  # Applies word-level punctuation removal
    # Remove ellipsis-like characters (…)
    text = text.str.replace(r"…", "", regex=True)  # Matches the Unicode ellipsis character '…'
    # Remove consecutive punctuation marks (e.g., !!!, ??)
    text = text.str.replace(r"[.!?;&]{1,}", "", regex=True)  # Matches one or more consecutive ., !, ;,& or ?
    # Remove single full stops, commas, colons, and hyphens
    text = text.str.replace(r"[.,:\-]", "", regex=True)  # Matches ., :, -, or ,
    # Remove emoticons using Unicode ranges
    text = text.str.replace(
        r"[\U0001F600-\U0001F64F" # Emoticons
        r"\U0001F300-\U0001F5FF"  # Miscellaneous Symbols and Pictographs
        r"\U0001F680-\U0001F6FF"  # Transport and Map Symbols
        r"\U0001F1E0-\U0001F1FF"  # Flags (iOS)
        r"\U00002600-\U000026FF"  # Miscellaneous Symbols
        r"\U00002700-\U000027BF"  # Dingbats
        r"\U0001F900-\U0001F9FF"  # Supplemental Symbols and Pictographs
        r"\U0001FA70-\U0001FAFF"  # Symbols and Pictographs Extended-A
        r"]+", 
        "", 
        regex=True
    )  # Matches Unicode ranges for various emoji and symbols
    # Remove words with less than 4 characters
    text = text.str.replace(r'\b\w{1,3}\b', '', regex=True)  # Matches whole words with length <= 3
    # Remove extra spaces caused by word removal
    text = text.str.replace(r'\s+', ' ', regex=True).str.strip()  # Collapses multiple spaces into one and trims
    return text
# =============================================================================  
def clean_tweets(texts):
    # This function cleans tweets in bulk using spaCy's nlp.pipe() for efficient 
    # processing.
    
    # Input Parameters:
    # - texts (list of str): List of text entries to clean.
    
    # Output Parameters:
    # - pd.Series: A pandas Series containing the cleaned text.
    
    cleaned_texts = []
    for doc in tqdm(nlp.pipe(texts, batch_size=1000, disable=["parser", "ner", "tagger"]), 
                    total=len(texts), desc="Cleaning tweets"):
        # Process tokens: retain punctuation, remove stopwords, non-alphanumeric tokens, and short words
        tokens = [
            token.text for token in doc
            if not token.is_stop and token.is_alpha and len(token.text) >= 4
        ]
        cleaned_texts.append(" ".join(tokens))
    
    # Return the cleaned texts as a pandas Series
    return pd.Series(cleaned_texts)
# =============================================================================
def plot_top_k_terms_histogram(text, k=10):
    # This function Generates a histogram of the top k most frequent terms in 
    # the preprocessed text of the tweets dataframe.
    
    # Input Parameters:
    # - text : Series object containing the preprocessed tweet content.
    # - k (int): Number of most frequent terms to display in the histogram.
    
    # Output Parameters:
    # - term_frequencies (dict): A dictionary where keys are terms and values 
    #                            are their frequencies.
    
    # Tokenize the text entries and flatten into a single list of words
    all_words = []
    text.dropna().apply(lambda x: all_words.extend(x.split()))
    
    # Count word frequencies
    word_counts = Counter(all_words)
    
    # Get the top k most frequent terms
    top_k_terms = word_counts.most_common(k)
    terms, frequencies = zip(*top_k_terms)
    

    # Set up a figure with a set of axes
    figure, axes = plt.subplots(1, 1, figsize=(10, 6))
    # Set a dark background
    plt.style.use('dark_background')
    # Generate the bar plot
    axes.bar(terms, frequencies, color='red', alpha=0.7)
    # Add axes labels
    axes.set_xlabel('Terms', color='white')
    axes.set_ylabel('Frequency', color='white')
    # Set the title string
    title_string = f"Top {k} Most Frequent Terms in Tweets"
    axes.set_title(title_string, color='white')
    # Add grid
    axes.grid(color='yellow', linestyle='--', linewidth=0.5, alpha=0.7)
    # Customize tick colors for the dark background
    axes.tick_params(axis='x', colors='white', labelrotation=45, labelsize=10)
    axes.tick_params(axis='y', colors='white')
    # Adjust layout to prevent clipping
    figure.tight_layout()
    # Show the plot
    plt.show()
    
    # Return the dictionary of term frequencies
    term_frequencies = dict(word_counts)
    return term_frequencies
    
# =============================================================================
# Set the csv file name containing the acquired data either to mati.csv or
# to tempi.csv
filename = 'mati.csv'

# Read the file into a pandas dataframe.
tweets_df = pd.read_csv(filename)
# Set names of the series objects that form the given dataframe.
tweets_df.columns = ["author_id","created_at","geo","tweet_id","lang","like_count",
                    "quote_count","reply_count","retweet_count","source","text"]
# Incorporate an additional column to store the created_at strings as 
# timestamp objects.
tweets_df["timestamps"] = pd.to_datetime(tweets_df['created_at'])
# Incorporate an additional column to store the extracted dates from the 
# corresponding timestamps.
tweets_df["dates"] = tweets_df["timestamps"].dt.date

# Compute the daily volume of tweets.
daily_volume_df = tweets_df.groupby("dates").size().reset_index(name="volume")
# Isolate the daily volume of tweets.
daily_volume = daily_volume_df["volume"]

# Calculate the time period in days that spans the dataset.
earliest_date = tweets_df["dates"].min()
latest_date = tweets_df["dates"].max()
days_period = (latest_date - earliest_date).days
# Calculate the number of dates in the dataset with non-zero volume of tweets.
non_zero_days = len(daily_volume)

# Report the earliest and latest dates in the dataset alonside with the total
# time duration in days.
print(f"Earliest date: {earliest_date}")
print(f"Latest date: {latest_date}")
print(f"Time period in days: {days_period}")
print(f"Number of non-zero volume days: {non_zero_days}")

# Update the daily volume dataframe to incorporate the missing dates with zero
# volume entries.
daily_volume_df = fill_missing_dates(daily_volume_df)

# Plot the daily volume of tweets since day zero for the complete time range of
# the dataset measured in days.
day_min = 1
day_max = len(daily_volume_df)
plot_daily_volume(daily_volume_df, day_min, day_max)

# Get the volume of tweets per unique author for the complete time range of the
# dataset measured in days.
author_volume_df = plot_author_volume(tweets_df, day_min, day_max)

# Report the total number of tweets and the corresponding total number of unique
# authors.
total_tweets = len(tweets_df)
unique_authors = len(author_volume_df)
print(f"{unique_authors} unique authors tweeted {total_tweets} tweets in total")

# Generate a new dataframe called author_volume_time_span which for each entry 
# will store the author id, the author volume and the time span in days between 
# the first and last tweet of every single author.

# Group by 'author_id' and compute the required metrics
author_volume_time_span = (
    tweets_df.groupby('author_id')['dates']
    .agg(
        first_tweet_date='min',   # First tweet date
        last_tweet_date='max',    # Last tweet date
        tweet_volume='count'      # Number of tweets
    )
    .reset_index()
)

# Ensure first_tweet_date and last_tweet_date are datetime
author_volume_time_span['first_tweet_date'] = pd.to_datetime(author_volume_time_span['first_tweet_date'])
author_volume_time_span['last_tweet_date'] = pd.to_datetime(author_volume_time_span['last_tweet_date'])

# Compute the time span in days
author_volume_time_span['time_span_days'] = (
    (author_volume_time_span['last_tweet_date'] - author_volume_time_span['first_tweet_date']).dt.days
)

# Sort the author_volume_time_span dataframe according to the time span in 
# descending order.
author_volume_time_span = author_volume_time_span.sort_values(
    by='time_span_days', ascending=False).reset_index(drop=True)

# Identify the unique tweets.

# Sort by timestamps in ascending order
tweets_df = tweets_df.sort_values(by='timestamps', ascending=True)

# Apply the text purification process.
tweets_df["text"] = preprocess_text(tweets_df["text"])
# Clean text in bulk and incorporate into the DataFrame
# tweets_df["cleaned_text"] = clean_tweets(tweets_df["text"].tolist())

# Drop duplicates based on the 'text' column, keeping the first occurrence
unique_tweets_df = tweets_df.drop_duplicates(subset='text', keep='first').reset_index(drop=True)

# Generate the histogram of the k top most frequent terms in the unique tweets.
term_frequencies = plot_top_k_terms_histogram(unique_tweets_df["text"], k=20)

# Short dictionary in descending order of frequency.
term_frequencies = dict(
    sorted(term_frequencies.items(), key=lambda item: item[1], reverse=True)
)


def remove_greek_tones(text):
    """ Removes diacritics (tones) from Greek text. """
    if isinstance(text, str):  # Ensure text is a string before processing
        return ''.join(c for c in unicodedata.normalize('NFD', text) if unicodedata.category(c) != 'Mn')
    return text  # Return unchanged if not a string

# Apply to dataset
tweets_df.loc[:, "text"] = tweets_df["text"].astype(str).apply(remove_greek_tones)

# Define location-based keywords and remove tones
location_keywords = ["ματι", "πυρκαγια", "συριζα", "φωτια", "τραγωδια", "νερκους", "φωτια", "ραφηνα", 
                     "κοκκινο λιμανακι", "νεκροι", "θυματα", "πυρκαγια",
    "ματι 2018", "πυρκαγια ματι", "καταστροφη ματι", "πυρκαγια αττικης 2018", "ματι αττικης", "ραφινα", 
    "νεος μαραθος", "κινετα", "μακρονησος", "23 ιουλιου 2018", "ιουλιος 2018", "καλοκαιρι 2018", "102 θυματα", 
    "150 τραυματιες", "χιλιαδες εκτασεις καμενα", "απωλειες περιουσιας", "απροσεξια", "κλιματικη αλλαγη", 
    "ανθρωπινη δραστηριοτητα", "αστυνομευση δασων", "οικολογικη καταστροφη", "ανθρωπινες απωλειες", 
    "οικονομικες ζημιες", "ψυχολογικα τραυματα", "διαμαρτυριες", "κριτικη στη διαχειριση", 
    "παραιτησεις κυβερνητικων στελεχων", "πυροσβεστικη", "πολιτικη προστασια", "εκκενωσεις", "ανθρωπιστικη βοηθεια", 
    "δικαστικες ερευνες", "ευθυνες", "αποζημιωσεις", "δικαστηρια", "μνημοσυνα", "ηρωισμος", "θυματα", "συλλυπητηρια"
]
location_keywords = [remove_greek_tones(word) for word in location_keywords]  # Ensure matching is fair

def count_author_keyword_usage(df, keywords):
    """ Computes the number of times each author used a keyword. """
    def keyword_count(texts):
        return sum(any(word in text for word in keywords) for text in texts)  # Optimized check

    author_keyword_counts = df.groupby("author_id")["text"].apply(keyword_count)
    
    # Identify authors with 0 keyword occurrences
    authors_with_keywords = author_keyword_counts[author_keyword_counts > 0]
    authors_removed = author_keyword_counts[author_keyword_counts == 0].index.tolist()
    
    # Count number of deleted rows and users
    initial_rows = len(df)
    initial_users = df["author_id"].nunique()
    
    filtered_df = df[df["author_id"].isin(authors_with_keywords.index)]
    
    rows_deleted = initial_rows - len(filtered_df)
    users_deleted = initial_users - filtered_df["author_id"].nunique()

    print(f"Number of rows deleted: {rows_deleted}")
    print(f"Number of authors deleted: {users_deleted}")

    return authors_with_keywords, filtered_df

# Apply function
author_keyword_counts, tweets_df_filtered = count_author_keyword_usage(tweets_df, location_keywords)

# Get top and bottom authors
authors_most_keywords = author_keyword_counts.sort_values(ascending=False).head(10)
authors_least_keywords = author_keyword_counts.sort_values(ascending=True).head(10)

# Print results
print("Top 10 Authors Using Keywords Most Frequently:")
print(authors_most_keywords)
print("\nTop 10 Authors Using Keywords Least Frequently:")
print(authors_least_keywords)

# Overwrite dataset with filtered authors
tweets_df = tweets_df_filtered  

def filter_tweets_by_keywords(df, keywords):
    """ Removes tweets that do not contain any of the specified keywords. """
    
    # Ensure keywords are lowercase for consistency
    keywords = [kw.lower() for kw in keywords]
    
    # Convert text column to lowercase for case-insensitive matching
    df["text"] = df["text"].str.lower()
    
    # Filter tweets that contain at least one keyword
    mask = df["text"].apply(lambda text: any(keyword in text for keyword in keywords))
    filtered_df = df[mask]
    
    # Calculate number of rows deleted
    rows_deleted = len(df) - len(filtered_df)
    print(f"Number of rows deleted: {rows_deleted}")

    return filtered_df

# Define relevant keywords
filter_keywords = ["ματι", "πυρκαγια", "συριζα", "φωτια", "τραγωδια", "νερκους", "φωτια", "ραφηνα", 
                     "κοκκινο λιμανακι", "νεκροι", "θυματα", "πυρκαγια",
    "ματι 2018", "πυρκαγια ματι", "καταστροφη ματι", "πυρκαγια αττικης 2018", "ματι αττικης", "ραφινα", 
    "νεος μαραθος", "κινετα", "μακρονησος", "23 ιουλιου 2018", "ιουλιος 2018", "καλοκαιρι 2018", "102 θυματα", 
    "150 τραυματιες", "χιλιαδες εκτασεις καμενα", "απωλειες περιουσιας", "απροσεξια", "κλιματικη αλλαγη", 
    "ανθρωπινη δραστηριοτητα", "αστυνομευση δασων", "οικολογικη καταστροφη", "ανθρωπινες απωλειες", 
    "οικονομικες ζημιες", "ψυχολογικα τραυματα", "διαμαρτυριες", "κριτικη στη διαχειριση", 
    "παραιτησεις κυβερνητικων στελεχων", "πυροσβεστικη", "πολιτικη προστασια", "εκκενωσεις", "ανθρωπιστικη βοηθεια", 
    "δικαστικες ερευνες", "ευθυνες", "αποζημιωσεις", "δικαστηρια", "μνημοσυνα", "ηρωισμος", "θυματα", "συλλυπητηρια"
]

# Apply filtering function
tweets_df = filter_tweets_by_keywords(tweets_df, filter_keywords)

def plot_tweet_volume(df):
    """Plots daily tweet volume."""
    daily_tweets = df.groupby("dates").size()
    plt.figure(figsize=(10,5))
    plt.plot(daily_tweets, marker="o", color="red")
    plt.xlabel("Date")
    plt.ylabel("Number of Tweets")
    plt.title("Daily Tweet Volume")
    plt.grid()
    plt.show()

plot_tweet_volume(tweets_df)

# SECOND TASK
def detect_temporal_bursts(df, window_size=7, threshold_factor=2):
    """
    Detects burst periods in tweet activity using a rolling average approach.
    
    - Computes daily tweet volume.
    - Applies a rolling mean to smooth data.
    - Identifies burst days where volume exceeds rolling mean + threshold * std.
    - Visualizes bursts using a time-series plot.
    
    Parameters:
    - df (DataFrame): The dataset containing tweet timestamps.
    - window_size (int): The rolling window size for smoothing (default: 7 days).
    - threshold_factor (float): Number of standard deviations above rolling mean to flag a burst (default: 2).
    
    Returns:
    - burst_days (DataFrame): A filtered DataFrame containing detected burst periods.
    """

    # Compute daily tweet volume
    daily_tweet_volume = df.groupby("dates").size().reset_index(name="tweet_volume")
    
    # Apply a rolling mean and standard deviation
    daily_tweet_volume["rolling_mean"] = daily_tweet_volume["tweet_volume"].rolling(window=window_size, min_periods=1).mean()
    daily_tweet_volume["rolling_std"] = daily_tweet_volume["tweet_volume"].rolling(window=window_size, min_periods=1).std()
    
    # Define burst threshold: rolling mean + (threshold_factor * rolling std)
    daily_tweet_volume["burst_threshold"] = daily_tweet_volume["rolling_mean"] + (threshold_factor * daily_tweet_volume["rolling_std"])
    
    # Identify burst days (where tweet volume exceeds threshold)
    daily_tweet_volume["is_burst"] = daily_tweet_volume["tweet_volume"] > daily_tweet_volume["burst_threshold"]
    
    # Filter only burst days
    burst_days = daily_tweet_volume[daily_tweet_volume["is_burst"]]

    # Visualization
    plt.figure(figsize=(12, 6))
    plt.plot(daily_tweet_volume["dates"], daily_tweet_volume["tweet_volume"], label="Daily Tweet Volume", color="blue")
    plt.plot(daily_tweet_volume["dates"], daily_tweet_volume["rolling_mean"], label="Rolling Mean", color="orange", linestyle="dashed")
    plt.fill_between(daily_tweet_volume["dates"], daily_tweet_volume["burst_threshold"], daily_tweet_volume["tweet_volume"], 
                     where=daily_tweet_volume["tweet_volume"] > daily_tweet_volume["burst_threshold"], 
                     color="red", alpha=0.3, label="Detected Bursts")
    
    plt.xlabel("Date")
    plt.ylabel("Tweet Volume")
    plt.title("Temporal Burst Detection in Tweet Activity")
    plt.legend()
    plt.xticks(rotation=45)
    plt.grid(alpha=0.5)
    plt.show()

    print(f"Number of burst days detected: {len(burst_days)}")
    
    return burst_days

# Apply function
burst_days_df = detect_temporal_bursts(tweets_df)

#THIRD TASK
# Ensure 'timestamps' is in datetime format
tweets_df.loc[:, "timestamps"] = pd.to_datetime(tweets_df["timestamps"])

# Group by author and compute activity metrics
author_activity = tweets_df.groupby("author_id").agg(
    total_tweets=("tweet_id", "count"),
    first_tweet=("timestamps", "min"),
    last_tweet=("timestamps", "max")
).reset_index()

# Compute time span in days
author_activity["activity_span_days"] = (author_activity["last_tweet"] - author_activity["first_tweet"]).dt.days

# Compute average time interval between tweets (in minutes)
def compute_avg_interval(author_id):
    author_tweets = tweets_df[tweets_df["author_id"] == author_id].sort_values("timestamps")
    time_diffs = author_tweets["timestamps"].diff().dropna().dt.total_seconds() / 60  # Convert to minutes
    return time_diffs.mean() if not time_diffs.empty else 0

# Apply the function to compute avg interval
author_activity["avg_time_interval_min"] = author_activity["author_id"].apply(compute_avg_interval)

# Normalize the metrics for ranking (higher tweets & span = better, lower interval = better)
author_activity["norm_tweets"] = author_activity["total_tweets"] / author_activity["total_tweets"].max()
author_activity["norm_span"] = author_activity["activity_span_days"] / author_activity["activity_span_days"].max()
author_activity["norm_interval"] = 1 - (author_activity["avg_time_interval_min"] / author_activity["avg_time_interval_min"].max())

# Weighted scoring system
author_activity["activity_score"] = (0.5 * author_activity["norm_tweets"] + 
                                     0.3 * author_activity["norm_span"] + 
                                     0.2 * author_activity["norm_interval"])

# Sort by activity score
author_activity = author_activity.sort_values(by="activity_score", ascending=False).reset_index(drop=True)

# Display the top authors
print("Top 10 Most Active Authors:")
display(author_activity.head(10))

# Save the results
author_activity.to_csv("author_activity_ranking.csv", index=False)
print("Saved author activity ranking to 'author_activity_ranking.csv'")

# Plot Top 10 Most Active Authors
plt.figure(figsize=(12, 6))
plt.barh(author_activity.head(10)["author_id"].astype(str), author_activity.head(10)["activity_score"], color="red")
plt.xlabel("Activity Score")
plt.ylabel("Author ID")
plt.title("Top 10 Most Active Authors")
plt.gca().invert_yaxis()  # Invert to show highest score on top
plt.show()

# TASK NUMBER 4
# Ensure timestamps column is in datetime format
tweets_df = tweets_df.copy()  # Prevents potential chained assignment issues
tweets_df.loc[:, "timestamps"] = pd.to_datetime(tweets_df["timestamps"])

# Extract the hour from timestamps
tweets_df = tweets_df.copy()  # Ensures a fresh copy to avoid chained assignment issues
tweets_df.loc[:, "hour"] = tweets_df["timestamps"].dt.hour

# Group by hour and compute the average tweet volume
hourly_tweet_volume = tweets_df.groupby("hour").size()

# Plot the tweet activity by hour
plt.figure(figsize=(12, 6))
plt.bar(hourly_tweet_volume.index, hourly_tweet_volume.values, color="red", alpha=0.7)
plt.xlabel("Hour of the Day")
plt.ylabel("Tweet Volume")
plt.title("Tweet Activity by Hour of the Day")
plt.xticks(range(24))  # Ensure all hours are displayed
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.show()

# Identify hours with the highest and lowest activity
most_active_hour = hourly_tweet_volume.idxmax()
least_active_hour = hourly_tweet_volume.idxmin()

print(f"Most Active Hour: {most_active_hour}:00 with {hourly_tweet_volume.max()} tweets")
print(f"Least Active Hour: {least_active_hour}:00 with {hourly_tweet_volume.min()} tweets")


# TASK NUMBER 5
# Ensure numerical columns are properly typed
tweets_df.loc[:, ["like_count", "retweet_count", "reply_count"]] = tweets_df[["like_count", "retweet_count", "reply_count"]].apply(pd.to_numeric, errors="coerce")

# Aggregate engagement metrics per author
engagement_metrics = tweets_df.groupby("author_id").agg(
    total_likes=("like_count", "sum"),
    total_retweets=("retweet_count", "sum"),
    total_replies=("reply_count", "sum"),
    total_tweets=("tweet_id", "count")  # Counting total tweets per author
).reset_index()

# Compute engagement rate per tweet
engagement_metrics["engagement_rate"] = (engagement_metrics["total_likes"] + engagement_metrics["total_retweets"] + engagement_metrics["total_replies"]) / engagement_metrics["total_tweets"]

# Rank authors based on engagement rate
engagement_metrics = engagement_metrics.sort_values(by="engagement_rate", ascending=False)

# Display top contributors by engagement rate
top_engaged_authors = engagement_metrics.head(10)

# Print results
print("Top 10 Authors by Engagement Rate:")
print(top_engaged_authors)

# Optional: Save to CSV
# engagement_metrics.to_csv("author_engagement_metrics.csv", index=False)

# TASK NUMBER 6
# Ensure timestamps are sorted per author
tweets_df = tweets_df.sort_values(by=["author_id", "timestamps"])

# Compute time differences between consecutive tweets for each author
tweets_df["time_diff"] = tweets_df.groupby("author_id")["timestamps"].diff()

# Convert time difference to minutes
tweets_df["time_diff_minutes"] = tweets_df["time_diff"].dt.total_seconds() / 60

# Define short and long gaps
short_gap_threshold = 1  # 1 minute
long_gap_threshold = 1440  # 1 day = 1440 minutes

# Group by author_id to compute statistics
time_gap_stats = tweets_df.groupby("author_id").agg(
    avg_time_gap=("time_diff_minutes", "mean"),
    std_time_gap=("time_diff_minutes", "std"),
    short_gaps=("time_diff_minutes", lambda x: (x < short_gap_threshold).sum()),
    long_gaps=("time_diff_minutes", lambda x: (x > long_gap_threshold).sum())
).reset_index()

# Format avg_time_gap and std_time_gap to hh:mm:ss for readability
time_gap_stats["avg_time_gap"] = pd.to_timedelta(time_gap_stats["avg_time_gap"], unit="m")
time_gap_stats["std_time_gap"] = pd.to_timedelta(time_gap_stats["std_time_gap"], unit="m")

# Display results
display(time_gap_stats.sort_values(by="avg_time_gap", ascending=False).head(20))

#TASK NUMBER 7
# Ensure timestamps are in datetime format and check if timezone is already set
tweets_df["timestamps"] = pd.to_datetime(tweets_df["timestamps"])

# If the 'timestamps' are already timezone-aware, convert them to UTC, otherwise localize
if tweets_df["timestamps"].dt.tz is not None:
    tweets_df["timestamps"] = tweets_df["timestamps"].dt.tz_convert("UTC")
else:
    tweets_df["timestamps"] = tweets_df["timestamps"].dt.tz_localize("UTC")

# Extract week and weekday
tweets_df["week_of_year"] = tweets_df["timestamps"].dt.isocalendar().week
tweets_df["day_of_week"] = tweets_df["timestamps"].dt.dayofweek  # 0=Monday, 6=Sunday

# Group by week and day of week to compute tweet volume
weekly_activity = tweets_df.groupby(["week_of_year", "day_of_week"]).size().unstack(fill_value=0)

# Set up the plot
plt.figure(figsize=(12, 6))
sns.heatmap(weekly_activity, cmap="Reds", annot=False, linewidths=0.5)

# Customize the axes
plt.xlabel("Day of the Week (0=Monday, 6=Sunday)")
plt.ylabel("Week of the Year")
plt.title("Weekly Tweet Activity Heatmap")

# Show the heatmap
plt.show()

# Group by author_id and compute total tweets and total retweets
retweet_stats = tweets_df.groupby("author_id").agg(
    total_tweets=pd.NamedAgg(column="text", aggfunc="count"),
    retweet_count=pd.NamedAgg(column="retweet_count", aggfunc="sum")  # Use the correct column
)

# Calculate retweet percentage and retweet-to-original ratio
retweet_stats["retweet_percentage"] = (retweet_stats["retweet_count"] / retweet_stats["total_tweets"]) * 100
retweet_stats["retweet_to_original_ratio"] = retweet_stats["retweet_count"] / (retweet_stats["total_tweets"] - retweet_stats["retweet_count"])

# Sort authors by retweet dependency
retweet_stats_sorted = retweet_stats.sort_values(by="retweet_percentage", ascending=False)

# Print top authors who rely the most on retweets
print("Top 10 Authors with Highest Retweet Dependency:")
print(retweet_stats_sorted.head(10))

# Plot histogram of retweet dependency
plt.figure(figsize=(10, 5))
plt.hist(retweet_stats["retweet_percentage"].dropna(), bins=30, color="red", alpha=0.7)
plt.xlabel("Retweet Percentage")
plt.ylabel("Number of Authors")
plt.title("Distribution of Retweet Dependency Across Users")
plt.grid(True, linestyle="--", alpha=0.6)
plt.show()

#TASK 9
def analyze_burst_origin(tweets_df, burst_days_df, time_window_hours=6):
    """ 
    Analyzes user contributions to bursts, identifying key authors.
    
    Parameters:
    - tweets_df: DataFrame containing tweet data with timestamps.
    - burst_days_df: DataFrame with detected burst periods (from Task 2).
    - time_window_hours: Time window before burst onset to analyze (default 6 hours).

    Returns:
    - A ranked DataFrame with top contributors to tweet bursts.
    """

    burst_analysis = []

    for _, burst in burst_days_df.iterrows():
        burst_start = pd.to_datetime(burst["dates"]).tz_localize("UTC")  
        pre_burst_start = burst_start - pd.Timedelta(hours=time_window_hours)  

        # Filter tweets during the burst period
        burst_tweets = tweets_df[tweets_df["timestamps"] >= burst_start]

        # Filter tweets in the pre-burst window
        pre_burst_tweets = tweets_df[(tweets_df["timestamps"] >= pre_burst_start) & 
                                     (tweets_df["timestamps"] < burst_start)]

        # Count tweets per author in burst and pre-burst windows
        burst_authors = burst_tweets.groupby("author_id").size().reset_index(name="burst_tweets")
        pre_burst_authors = pre_burst_tweets.groupby("author_id").size().reset_index(name="pre_burst_tweets")

        # Merge to compare author activity before and during bursts
        authors_contribution = pd.merge(pre_burst_authors, burst_authors, on="author_id", how="outer").fillna(0)

        # Calculate contribution percentage
        authors_contribution["contribution_percentage"] = (
            authors_contribution["burst_tweets"] / 
            (authors_contribution["burst_tweets"] + authors_contribution["pre_burst_tweets"]) * 100
        ).fillna(0)  # Avoid division by zero

        # ✅ **Fix: Compute `first_tweets` before using it**
        first_tweets = pre_burst_tweets.groupby("author_id")["timestamps"].min().reset_index()

        # Compute lag time (how early authors started tweeting before the burst)
        if not first_tweets.empty:
            first_tweets["lag_time"] = (burst_start - first_tweets["timestamps"]).dt.total_seconds() / 3600
        else:
            first_tweets["lag_time"] = None  # No valid lag time available

        # Merge lag time data
        authors_contribution = pd.merge(authors_contribution, first_tweets[["author_id", "lag_time"]], on="author_id", how="left")

        # Store burst-specific analysis
        authors_contribution["burst_start"] = burst_start
        burst_analysis.append(authors_contribution)

    # Combine all burst analyses
    burst_origin_df = pd.concat(burst_analysis, ignore_index=True)

    # Rank authors by contribution percentage
    ranked_authors = burst_origin_df.sort_values(by="contribution_percentage", ascending=False)

    return ranked_authors

# Apply burst-origin analysis
ranked_burst_authors = analyze_burst_origin(tweets_df, burst_days_df)

# Display top contributors to tweet bursts
print("Top 10 Key Contributors to Bursts:")
print(ranked_burst_authors.head(10))

#TASK 10
def analyze_influential_authors(ranked_burst_authors, tweets_df, threshold=10):
    """
    Identifies potentially influential or manipulative authors based on:
    - Consistent high contribution to bursts.
    - Early tweets before burst onset.
    - High retweet-to-original content ratio.
    - Coordinated tweet timing patterns.

    Parameters:
    - ranked_burst_authors (DataFrame): Output from Task 9 with author contributions to bursts.
    - tweets_df (DataFrame): Full dataset containing all tweets.
    - threshold (int): Minimum number of bursts an author must appear in to be flagged.

    Returns:
    - influential_authors (DataFrame): Ranked list of potentially influential authors.
    """

    # Identify authors consistently contributing to bursts
    burst_contributors = ranked_burst_authors.groupby("author_id")["contribution_percentage"].agg(["count", "mean"]).reset_index()
    burst_contributors.columns = ["author_id", "burst_count", "avg_contribution"]
    
    # Filter authors who contributed to at least `threshold` bursts
    burst_contributors = burst_contributors[burst_contributors["burst_count"] >= threshold]

    #  Identify early burst initiators (catalysts)
    catalysts = ranked_burst_authors.groupby("author_id")["lag_time"].mean().reset_index()
    catalysts.columns = ["author_id", "avg_lag_time"]

    # Merge catalyst data
    burst_contributors = pd.merge(burst_contributors, catalysts, on="author_id", how="left")

    # Compute retweet influence (Task 8)
    retweet_data = tweets_df.groupby("author_id")["retweet_count"].agg(["sum", "count"]).reset_index()
    retweet_data.columns = ["author_id", "total_retweets", "total_tweets"]
    retweet_data["retweet_ratio"] = retweet_data["total_retweets"] / retweet_data["total_tweets"]

    # Merge retweet influence data
    burst_contributors = pd.merge(burst_contributors, retweet_data, on="author_id", how="left")

    # Detect coordinated tweet timing patterns
    tweets_df["hour"] = tweets_df["timestamps"].dt.hour
    tweet_timing = tweets_df.groupby("author_id")["hour"].std().reset_index()
    tweet_timing.columns = ["author_id", "timing_variance"]
    
    # Merge timing variance
    burst_contributors = pd.merge(burst_contributors, tweet_timing, on="author_id", how="left")

    # Ranking: Sort by burst contribution & retweet ratio
    burst_contributors = burst_contributors.sort_values(by=["avg_contribution", "retweet_ratio"], ascending=False)

    return burst_contributors

# Apply analysis
influential_authors_df = analyze_influential_authors(ranked_burst_authors, tweets_df)

# Display top 10 potentially influential authors
print("Top 10 Potentially Influential or Manipulative Authors:")
print(influential_authors_df.head(10))


# Visualization: Contribution vs. Retweet Ratio
plt.figure(figsize=(10,6))
plt.scatter(influential_authors_df["avg_contribution"], influential_authors_df["retweet_ratio"], alpha=0.7, color="blue")
plt.xlabel("Average Contribution to Bursts (%)")
plt.ylabel("Retweet-to-Original Ratio")
plt.title("Influence Analysis: Contribution vs. Retweet Ratio")
plt.grid(alpha=0.5)
plt.show()
