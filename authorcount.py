import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Read the CSV file
df = pd.read_csv('migraine.csv')

# Count occurrences of each uniqueId
author_counts = df['uniqueId'].value_counts()

# Filter authors with more than one post
multiple_post_authors = author_counts[author_counts > 1]

# Sort by count (descending)
multiple_post_authors = multiple_post_authors.sort_values(ascending=False)

if len(multiple_post_authors) > 0:
    # Create subplots
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Top Authors by Post Count', 'Distribution of Post Counts'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # Top authors (limit to top 20 for readability)
    top_authors = multiple_post_authors.head(20)
    author_labels = [f"Author_{i+1}" for i in range(len(top_authors))]
    
    fig.add_trace(
        go.Bar(y=author_labels, x=top_authors.values, 
               orientation='h', name='Post Count', 
               marker_color='lightblue',
               text=top_authors.values, textposition='outside'),
        row=1, col=1
    )
    
    # Distribution histogram
    fig.add_trace(
        go.Histogram(x=multiple_post_authors.values, 
                    nbinsx=min(20, len(multiple_post_authors)),
                    name='Distribution', marker_color='coral',
                    opacity=0.7),
        row=1, col=2
    )
    

    
    # Print detailed results
    print("Authors with Multiple Posts:")
    print("-" * 50)
    print(f"{'Rank':<6} {'Author ID':<20} {'Post Count':<12}")
    print("-" * 50)
    
    for i, (author_id, count) in enumerate(multiple_post_authors.head(20).items(), 1):
        print(f"{i:<6} {author_id:<20} {count:<12}")
    
    if len(multiple_post_authors) > 20:
        print(f"\n... and {len(multiple_post_authors) - 20} more authors")
    
    print(f"\nSummary Statistics:")
    print(f"Total unique authors: {len(author_counts)}")
    print(f"Authors with multiple posts: {len(multiple_post_authors)}")
    print(f"Percentage of authors with multiple posts: {len(multiple_post_authors)/len(author_counts)*100:.1f}%")
    print(f"Maximum posts by single author: {multiple_post_authors.max()}")
    print(f"Average posts per multi-posting author: {multiple_post_authors.mean():.1f}")

else:
    # Create a simple message plot
    fig = go.Figure()
    fig.add_annotation(
        text="No authors found with multiple posts",
        xref="paper", yref="paper",
        x=0.5, y=0.5, xanchor='center', yanchor='middle',
        font=dict(size=20)
    )
    fig.update_layout(
        title="<b>Authors with Multiple Posts Analysis</b>",
        title_x=0.5,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        template="plotly_white"
    )
    
    fig.write_html("multiple_post_authors.html")
    fig.write_image("multiple_post_authors.png", width=800, height=400)
    
    print("No authors found with multiple posts.")

print("\nFiles saved:")
print("- multiple_post_authors.html")
print("- multiple_post_authors.png")


'''    # Update layout
    fig.update_layout(
        height=600,
        width=1200,
        title_text="<b>Authors with Multiple Posts Analysis</b>",
        title_x=0.5,
        showlegend=False,
        template="plotly_white"
    )
    
    # Update axes
    fig.update_xaxes(title_text="Number of Posts", row=1, col=1)
    fig.update_yaxes(title_text="Authors", row=1, col=1, categoryorder='total ascending')
    fig.update_xaxes(title_text="Number of Posts", row=1, col=2)
    fig.update_yaxes(title_text="Number of Authors", row=1, col=2)
    
    # Save as HTML and PNG
    fig.write_html("multiple_post_authors.html")
    fig.write_image("multiple_post_authors.png", width=1200, height=600)'''