import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

# Read the CSV file
df = pd.read_csv('migraine.csv')

# Clean the diggCount data
df['diggCount'] = pd.to_numeric(df['diggCount'], errors='coerce')
df = df.dropna(subset=['diggCount'])

# Calculate statistics
stats = df['diggCount'].describe()

# Create subplots
fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=('Distribution of Dig Counts', 'Box Plot of Dig Counts',
                   'Log-Scale Distribution', 'Cumulative Distribution'),
    specs=[[{"secondary_y": False}, {"secondary_y": False}],
           [{"secondary_y": False}, {"secondary_y": False}]]
)

# 1. Histogram
fig.add_trace(
    go.Histogram(x=df['diggCount'], nbinsx=50, name='Dig Counts',
                marker_color='skyblue', opacity=0.7),
    row=1, col=1
)

# Add mean and median lines
fig.add_vline(x=df['diggCount'].mean(), line_dash="dash", line_color="red",
              annotation_text=f"Mean: {df['diggCount'].mean():.1f}", row=1, col=1)
fig.add_vline(x=df['diggCount'].median(), line_dash="dash", line_color="orange",
              annotation_text=f"Median: {df['diggCount'].median():.1f}", row=1, col=1)

# 2. Box plot
fig.add_trace(
    go.Box(y=df['diggCount'], name='Dig Counts', marker_color='lightgreen'),
    row=1, col=2
)

# 3. Log scale histogram (if there are very high values)
if df['diggCount'].max() > df['diggCount'].mean() * 10:
    log_data = np.log1p(df['diggCount'])  # log(1+x) to handle zeros
    fig.add_trace(
        go.Histogram(x=log_data, nbinsx=50, name='Log Dig Counts',
                    marker_color='coral', opacity=0.7),
        row=2, col=1
    )
else:
    fig.add_trace(
        go.Histogram(x=df['diggCount'], nbinsx=30, name='Dig Counts Alt',
                    marker_color='coral', opacity=0.7),
        row=2, col=1
    )

# 4. Cumulative distribution
sorted_digs = np.sort(df['diggCount'])
cumulative = np.arange(1, len(sorted_digs) + 1) / len(sorted_digs)
fig.add_trace(
    go.Scatter(x=sorted_digs, y=cumulative, mode='lines',
              name='Cumulative', line=dict(color='purple', width=2)),
    row=2, col=2
)

'''# Update layout
fig.update_layout(
    height=800,
    width=1200,
    title_text="<b>Dig Count Distribution Analysis</b>",
    title_x=0.5,
    showlegend=False,
    template="plotly_white"
)

# Update axes labels
fig.update_xaxes(title_text="Dig Count", row=1, col=1)
fig.update_yaxes(title_text="Frequency", row=1, col=1)
fig.update_yaxes(title_text="Dig Count", row=1, col=2)
fig.update_xaxes(title_text="Log(1 + Dig Count)" if df['diggCount'].max() > df['diggCount'].mean() * 10 else "Dig Count", row=2, col=1)
fig.update_yaxes(title_text="Frequency", row=2, col=1)
fig.update_xaxes(title_text="Dig Count", row=2, col=2)
fig.update_yaxes(title_text="Cumulative Probability", row=2, col=2)

# Save as HTML and PNG
fig.write_html("dig_count_distribution.html")
fig.write_image("dig_count_distribution.png", width=1200, height=800)'''

# Print detailed statistics
print("Dig Count Distribution Analysis:")
print("=" * 40)
print(f"Total posts analyzed: {len(df)}")
print(f"Mean dig count: {stats['mean']:.2f}")
print(f"Median dig count: {stats['50%']:.2f}")
print(f"Standard deviation: {stats['std']:.2f}")
print(f"Minimum: {stats['min']:.0f}")
print(f"Maximum: {stats['max']:.0f}")
print(f"25th percentile: {stats['25%']:.2f}")
print(f"75th percentile: {stats['75%']:.2f}")

# Additional insights
print(f"\nAdditional Insights:")
print(f"Posts with 0 digs: {(df['diggCount'] == 0).sum()} ({(df['diggCount'] == 0).mean()*100:.1f}%)")
print(f"Posts with >100 digs: {(df['diggCount'] > 100).sum()} ({(df['diggCount'] > 100).mean()*100:.1f}%)")
print(f"Posts with >1000 digs: {(df['diggCount'] > 1000).sum()} ({(df['diggCount'] > 1000).mean()*100:.1f}%)")

# Top performing posts
top_posts = df.nlargest(10, 'diggCount')[['diggCount', 'text', 'uniqueId']]
print(f"\nTop 10 Posts by Dig Count:")
print("-" * 60)
for i, (_, row) in enumerate(top_posts.iterrows(), 1):
    text_preview = str(row['text'])[:50] + "..." if len(str(row['text'])) > 50 else str(row['text'])
    print(f"{i:2d}. {row['diggCount']:>6.0f} digs - {text_preview}")

print("\nFiles saved:")
print("- dig_count_distribution.html")
print("- dig_count_distribution.png")