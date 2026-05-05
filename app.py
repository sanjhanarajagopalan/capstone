import pandas as pd
import dash
from dash import dcc, html
import plotly.express as px

df = pd.read_csv("spacex_clean.csv")
app = dash.Dash(__name__)
fig1 = px.pie(df, names='success', title='Launch Success Pie Chart')
fig2 = px.scatter(df, x='year', y='success', title='Year vs Success')
app.layout = html.Div([html.H1("SpaceX Dashboard"), dcc.Graph(figure=fig1), dcc.Graph(figure=fig2)])
if __name__ == '__main__':
    app.run_server(debug=True)
