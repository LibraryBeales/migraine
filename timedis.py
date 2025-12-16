import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio
from datetime import datetime

# Install kaleido for static image export if not already installed
# pip install -U kaleido

# Read the CSV file
df = pd.read_csv('migraine.csv')

# Convert createTimeISO to datetime
df['createTimeISO'] = pd.to_datetime(df['createTimeISO'])

# Create time-based groupings
df['date'] = df['createTimeISO'].dt.date
df['hour'] = df['createTimeISO'].dt.hour
df['day_of_week'] = df['createTimeISO'].dt.day_name()

# Create subplots
fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=('Posts Distribution by Date', 'Posts Distribution by Hour of Day',
                   'Posts Distribution by Day of Week', 'Posts Timeline Distribution'),
    specs=[[{"secondary_y": False}, {"secondary_y": False}],
           [{"secondary_y": False}, {"secondary_y": False}]]
)

# 1. Posts by date
daily_counts = df.groupby('date').size().reset_index(name='count')
fig.add_trace(
    go.Scatter(x=daily_counts['date'], y=daily_counts['count'], 
               mode='lines+markers', name='Daily Posts', 
               line=dict(color='blue', width=2)),
    row=1, col=1
)

# 2. Posts by hour of day
hourly_counts = df.groupby('hour').size().reset_index(name='count')
fig.add_trace(
    go.Bar(x=hourly_counts['hour'], y=hourly_counts['count'], 
           name='Hourly Posts', marker_color='skyblue'),
    row=1, col=2
)

# 3. Posts by day of week
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
day_counts = df.groupby('day_of_week').size().reindex(day_order).reset_index(name='count')
fig.add_trace(
    go.Bar(x=day_counts['day_of_week'], y=day_counts['count'], 
           name='Daily Posts', marker_color='lightcoral'),
    row=2, col=1
)

# 4. Timeline histogram
fig.add_trace(
    go.Histogram(x=df['createTimeISO'], nbinsx=50, name='Timeline', 
                marker_color='green', opacity=0.7),
    row=2, col=2
)

# Update layout
fig.update_layout(
    height=800,
    title_text="<b>Time Distribution Analysis of Posts</b>",
    title_x=0.5,
    showlegend=False,
    template="plotly_white"
)

# Update x-axis labels
fig.update_xaxes(title_text="Date", row=1, col=1)
fig.update_xaxes(title_text="Hour", row=1, col=2)
fig.update_xaxes(title_text="Day of Week", row=2, col=1)
fig.update_xaxes(title_text="Time", row=2, col=2)

# Update y-axis labels
fig.update_yaxes(title_text="Number of Posts", row=1, col=1)
fig.update_yaxes(title_text="Number of Posts", row=1, col=2)
fig.update_yaxes(title_text="Number of Posts", row=2, col=1)
fig.update_yaxes(title_text="Frequency", row=2, col=2)

# Save as HTML and PNG
fig.write_html("time_distribution_analysis.html")
fig.write_image("time_distribution_analysis.png", width=1200, height=800)

# Print summary statistics
print("Time Distribution Summary:")
print(f"Total posts: {len(df)}")
print(f"Date range: {df['createTimeISO'].min()} to {df['createTimeISO'].max()}")
print(f"Most active day: {day_counts.loc[day_counts['count'].idxmax(), 'day_of_week']} ({day_counts['count'].max()} posts)")
print(f"Most active hour: {hourly_counts.loc[hourly_counts['count'].idxmax(), 'hour']}:00 ({hourly_counts['count'].max()} posts)")

print("\nFiles saved:")
print("- time_distribution_analysis.html")
print("- time_distribution_analysis.png")