import plotly.express as px

from refresher_2026.test_pydantic import main as tp

df = px.data.tips()
fig = px.box(df, y="total_bill")
fig.show()


# asdasd
