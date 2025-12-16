import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Try to import kaleido
try:
    import kaleido
    KALEIDO_AVAILABLE = True
    print("Kaleido successfully imported")
except ImportError:
    KALEIDO_AVAILABLE = False
    print("Kaleido not available - will only save HTML files")

# Install vaderSentiment if not already installed
# pip install vaderSentiment

# Read the CSV file
df = pd.read_csv('migraine.csv')

# Initialize VADER analyzer
analyzer = SentimentIntensityAnalyzer()

def get_sentiment_scores(text):
    """Get sentiment scores for a text"""
    if pd.isna(text):
        return {'compound': 0, 'pos': 0, 'neu': 0, 'neg': 0}
    
    scores = analyzer.polarity_scores(str(text))
    return scores

def classify_sentiment(compound_score):
    """Classify sentiment based on compound score"""
    if compound_score >= 0.05:
        return 'Positive'
    elif compound_score <= -0.05:
        return 'Negative'
    else:
        return 'Neutral'

# Apply sentiment analysis
print("Performing sentiment analysis...")
sentiment_scores = df['text'].apply(get_sentiment_scores)

# Extract individual scores
df['sentiment_compound'] = sentiment_scores.apply(lambda x: x['compound'])
df['sentiment_positive'] = sentiment_scores.apply(lambda x: x['pos'])
df['sentiment_neutral'] = sentiment_scores.apply(lambda x: x['neu'])
df['sentiment_negative'] = sentiment_scores.apply(lambda x: x['neg'])
df['sentiment_label'] = df['sentiment_compound'].apply(classify_sentiment)

# Create subplots - NOTE: Using domain type for pie chart
fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=('Distribution of Sentiment Scores', 'Sentiment Distribution',
                   'Sentiment Components Distribution', 'Average Sentiment Over Time'),
    specs=[[{"secondary_y": False}, {"type": "domain"}],  # Changed second subplot to domain type
           [{"secondary_y": False}, {"secondary_y": False}]]
)

# 1. Distribution of compound scores
fig.add_trace(
    go.Histogram(x=df['sentiment_compound'], nbinsx=50, name='Sentiment Scores',
                marker_color='lightblue', opacity=0.7),
    row=1, col=1
)

# Add threshold lines
fig.add_vline(x=0, line_dash="dash", line_color="red", 
              annotation_text="Neutral (0)", row=1, col=1)
fig.add_vline(x=0.05, line_dash="dash", line_color="green",
              annotation_text="Positive threshold", row=1, col=1)
fig.add_vline(x=-0.05, line_dash="dash", line_color="orange",
              annotation_text="Negative threshold", row=1, col=1)

# 2. Sentiment label distribution (pie chart) - Now works with domain type
sentiment_counts = df['sentiment_label'].value_counts()
colors = ['lightgreen', 'lightcoral', 'lightgray']
fig.add_trace(
    go.Pie(labels=sentiment_counts.index, values=sentiment_counts.values,
           name="Sentiment Distribution", marker_colors=colors),
    row=1, col=2
)

# 3. Box plot of sentiment components
components = ['sentiment_positive', 'sentiment_neutral', 'sentiment_negative']
component_names = ['Positive', 'Neutral', 'Negative']
component_colors = ['lightblue', 'lightgray', 'lightcoral']

for i, (component, name, color) in enumerate(zip(components, component_names, component_colors)):
    fig.add_trace(
        go.Box(y=df[component], name=name, marker_color=color,
               offsetgroup=i, x0=name),  # Added x0 and offsetgroup for proper positioning
        row=2, col=1
    )

# 4. Sentiment over time (if createTimeISO is available)
if 'createTimeISO' in df.columns:
    try:
        df['createTimeISO'] = pd.to_datetime(df['createTimeISO'])
        df['date'] = df['createTimeISO'].dt.date
        daily_sentiment = df.groupby('date')['sentiment_compound'].mean().reset_index()
        
        fig.add_trace(
            go.Scatter(x=daily_sentiment['date'], y=daily_sentiment['sentiment_compound'],
                      mode='lines+markers', name='Daily Sentiment',
                      line=dict(color='purple', width=2)),
            row=2, col=2
        )
        
        fig.add_hline(y=0, line_dash="dash", line_color="red", 
                      opacity=0.5, row=2, col=2)
    except Exception as e:
        print(f"Error processing time data: {e}")
        fig.add_annotation(
            text="Error processing time data",
            xref="x4", yref="y4",
            x=0.5, y=0.5, xanchor='center', yanchor='middle',
            font=dict(size=16), row=2, col=2
        )
else:
    fig.add_annotation(
        text="Time data not available",
        xref="x4", yref="y4",
        x=0.5, y=0.5, xanchor='center', yanchor='middle',
        font=dict(size=16), row=2, col=2
    )

# Update layout
fig.update_layout(
    height=800,
    width=1200,
    title_text="<b>Sentiment Analysis Results</b>",
    title_x=0.5,
    showlegend=True,
    template="plotly_white"
)

# Update axes labels
fig.update_xaxes(title_text="Compound Sentiment Score", row=1, col=1)
fig.update_yaxes(title_text="Frequency", row=1, col=1)
fig.update_xaxes(title_text="Sentiment Components", row=2, col=1)
fig.update_yaxes(title_text="Score", row=2, col=1)
if 'createTimeISO' in df.columns:
    fig.update_xaxes(title_text="Date", row=2, col=2)
    fig.update_yaxes(title_text="Average Sentiment", row=2, col=2)

# Save files with error handling
print("Saving visualization files...")

# Always save HTML (this always works)
fig.write_html("sentiment_analysis_results.html")
print("✓ Saved: sentiment_analysis_results.html")

# Try to save PNG only if kaleido is available
if KALEIDO_AVAILABLE:
    try:
        fig.write_image("sentiment_analysis_results.png", width=1200, height=800)
        print("✓ Saved: sentiment_analysis_results.png")
    except Exception as e:
        print(f"✗ Could not save PNG file: {e}")
        print("  HTML file saved successfully and can be viewed in any browser")
else:
    print("✗ PNG export not available (kaleido not installed)")
    print("  HTML file saved successfully and can be viewed in any browser")

# Create a separate pie chart for better visualization
pie_fig = px.pie(values=sentiment_counts.values, names=sentiment_counts.index,
                 title='<b>Sentiment Distribution</b>',
                 color_discrete_sequence=['lightgreen', 'lightcoral', 'lightgray'])

pie_fig.update_layout(
    title_x=0.5,
    template="plotly_white",
    width=600,
    height=500
)

pie_fig.write_html("sentiment_pie_chart.html")
print("✓ Saved: sentiment_pie_chart.html")

if KALEIDO_AVAILABLE:
    try:
        pie_fig.write_image("sentiment_pie_chart.png", width=600, height=500)
        print("✓ Saved: sentiment_pie_chart.png")
    except Exception as e:
        print(f"✗ Could not save pie chart PNG: {e}")

# Print summary statistics
print("\nSentiment Analysis Results:")
print("=" * 40)
print(f"Total posts analyzed: {len(df)}")
print(f"Average sentiment score: {df['sentiment_compound'].mean():.3f}")
print(f"Median sentiment score: {df['sentiment_compound'].median():.3f}")
print(f"Standard deviation: {df['sentiment_compound'].std():.3f}")

print(f"\nSentiment Distribution:")
for label, count in sentiment_counts.items():
    percentage = (count / len(df)) * 100
    print(f"{label}: {count} posts ({percentage:.1f}%)")

# Most positive and negative posts
print(f"\nMost Positive Posts:")
most_positive = df.nlargest(5, 'sentiment_compound')[['sentiment_compound', 'text']]
for i, (_, row) in enumerate(most_positive.iterrows(), 1):
    text_preview = str(row['text'])[:80] + "..." if len(str(row['text'])) > 80 else str(row['text'])
    print(f"{i}. Score: {row['sentiment_compound']:.3f} - {text_preview}")

print(f"\nMost Negative Posts:")
most_negative = df.nsmallest(5, 'sentiment_compound')[['sentiment_compound', 'text']]
for i, (_, row) in enumerate(most_negative.iterrows(), 1):
    text_preview = str(row['text'])[:80] + "..." if len(str(row['text'])) > 80 else str(row['text'])
    print(f"{i}. Score: {row['sentiment_compound']:.3f} - {text_preview}")

# Save the updated CSV with sentiment scores
df.to_csv('your_file_with_sentiment.csv', index=False)
print(f"\nUpdated CSV saved as 'your_file_with_sentiment.csv'")

print("\nFiles saved:")
print("- sentiment_analysis_results.html (main dashboard)")
print("- sentiment_pie_chart.html (standalone pie chart)")
if KALEIDO_AVAILABLE:
    print("- sentiment_analysis_results.png")
    print("- sentiment_pie_chart.png")