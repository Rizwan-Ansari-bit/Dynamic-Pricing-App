import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px

# PAGE CONFIG

st.set_page_config(page_title="Demand Analytics App",layout="wide")
st.title("Streamlit Analytics Application")
st.caption("Observe -> Predict -> Forecast")
st.markdown("""
    <style>
    .main{
            background-color:#f9fafb;
            }
    .css-1d391kg{
            color:white;
            }
    [data-testid="metric-container"]{
            background-color:white;
            padding:16px;
            border-radius:12px;
            box-shadow:0px 4px 10px
            rgba(0,0,0,0.08);
            }
    h1,h2,h3{
            color:#111827;
            }
    .stButtons>button{
            background-color:#2563eb;
            color:white;
            border-radius:8px;
            height:3em;
            }
    .stButton>button:hover{
            background-color:#1d4ed8;
            }
            </style>  """,unsafe_allow_html=True)

# LOAD DATA

def load_data():
    df=pd.read_csv("cleaned_data.csv",parse_dates=["date"])
    return df

df=load_data()


# SIDEBAR NAVIGATION

st.sidebar.header("Navigation")
page=st.sidebar.radio(
    "Go to",
    [
        "Dashboard Overview",
        "Demand Prediction",
        "Time Series Forecasting",
        "Pricing & Revenue Insights"
    ]
)

# Global Filters

category=st.sidebar.multiselect(
    "Product Category",
    options=df["category"].unique(),
    default=df["category"].unique(),
    key="category_filter"
)

product_id=st.sidebar.multiselect(
    "Product ID",
    options=df["product_id"].unique(),
    key="product_id_filter"
)

date_range=st.sidebar.date_input(
    "Date Range",
    [df["date"].min(),
     df["date"].max()]
)

season=st.sidebar.multiselect(
    "Season",
    df["season"].unique(),

default=df["season"].unique(),
key="season_filter"
)

day_of_week=st.sidebar.multiselect(
    "Day of Week",
    df["day_of_week"].unique(),

default=df["day_of_week"].unique(),
key="day_of_week_filter"
)

# APPLY FILTERS

filtered_df=df[
    (df["category"].isin(category)) &
    (df["season"].isin(season)) &
    (df["day_of_week"].isin(day_of_week)) &
    (df["date"]>=pd.to_datetime(date_range[0])) &
    (df["date"]<=pd.to_datetime(date_range[1]))
]

if product_id:
    filtered_df=filtered_df[filtered_df["product_id"].isin(product_id)]

# PAGE 1

if page=="Dashboard Overview":
    st.subheader("Descriptive Analytics (EDA)")
    col1, col2, col3,col4,col5=st.columns(5)
    col1.metric("Total Revenue", f"₹{filtered_df["revenue"].sum():,.0f}")
    col2.metric("Total Units Sold", int(filtered_df["units_sold"].sum()))
    col3.metric("Average Price", f"₹{filtered_df["price"].mean():.2f}")
    col4.metric("Average Discount %",f"{filtered_df['discount_pct'].mean():,.2f}%")
    col5.metric("Average Inventory",int(filtered_df["inventory_level"].mean()))

    sample_df=filtered_df.sample(200,random_state=42)


    st.subheader("Time & Trend")
    st.divider()
    st.write("Units Sold Over Time")
    fig1=px.line(sample_df.groupby("date")["units_sold"].sum().reset_index(),x="date",y="units_sold")
    st.plotly_chart(fig1,use_container_width=True)
    key="usot"
    fig1.update_layout(
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=40,r=40,t=60,b=40)
    )

    st.divider()
    st.write("Revenue Over Time")
    fig2=px.line(sample_df.groupby("date")["revenue"].sum().reset_index(),x="date",y="revenue")
    st.plotly_chart(fig2,use_container_width=True)
    key="rvot"
    fig2.update_layout(
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=40,r=40,t=60,b=40)
    )

    st.subheader("Seasonality & Weekly Patterns")
    st.divider()

    st.write("Season vs Average Units Sold")
    season_avg=sample_df.groupby("season")["units_sold"].mean().reset_index()
    st.plotly_chart(px.bar(season_avg,x="season",y="units_sold"))

    st.write("Day of Week vs Average Units Sold")
    dow_avg=sample_df.groupby("day_of_week")["units_sold"].mean().reset_index()
    st.plotly_chart(px.bar(dow_avg,x="day_of_week",y="units_sold"))

    st.write("Heatmap: Day of Week x Season")
    heatmap=sample_df.pivot_table(
        values="units_sold",
        index="day_of_week",
        columns="season",
        aggfunc="mean"
    )
    st.plotly_chart(px.imshow(heatmap))

    st.subheader("Product & Pricing")
    st.divider()
    st.write("Category vs Units Sold")
    cat_unit=sample_df.groupby("category")["units_sold"].sum().reset_index()
    st.plotly_chart(px.bar(cat_unit,x="category",y="units_sold"),True)

    st.write("Price vs Units Sold")
    st.plotly_chart(px.scatter(sample_df,x="price",y="units_sold"),True)

    st.write("Price vs Competitor Price")
    st.plotly_chart(px.scatter(sample_df,x="price",y="competitor_price"),True)

# PAGE 2

elif page=="Demand Prediction":
    st.subheader("Demand / Sales Prediction")
    cost=st.slider("Cost Price",50,1800,300)
    price=st.slider("Sell Price",50,2000,200)
    discount=st.slider("Discount % ",0,50,10)
    competitor_price=st.slider("Competitor Price",50,2000,220)
    inventory=st.slider("Inventory Level",0,1000,350)
    season_enc=st.selectbox("Season (Encoded)",[0,1,2,3])
    day_enc=st.selectbox("Day (Encoded)",list(range(7)))

    if st.button("Predict Demand"):
        predict_demand=max(0, int(600-(price*0.8+discount*4)-(competitor_price*0.3)+(inventory*0.2)))
        revenue=price*predict_demand
        profit=(price-cost)*predict_demand
        st.success(f"Predicted Units Sold:{int(predict_demand)}")
        st.info(f"Expected Revenue: ₹{revenue:,.0f}")
        st.info(f"Expected Profit: ₹{profit:,.0f}")

# PAGE 3
    

elif page=="Time Series Forecasting":
    from statsmodels.tsa.arima.model import ARIMA

    sample_df=filtered_df.sample(200,random_state=42)

    
    st.subheader("Time Series Forecasting")

    daily_demand=(sample_df.groupby("date")["units_sold"].sum().asfreq("D"))
    model=ARIMA(daily_demand,order=(1,1,1))
    model_fit=model.fit()
    forecast=model_fit.forecast(steps=30)

    forecast_df=forecast.reset_index()
    forecast_df.columns=["date","forecast"]
    hist_df=daily_demand.reset_index()
    hist_df.columns=["date","units_sold"]
    fig=px.line(hist_df,x="date",y="units_sold",title="Demand Forecast (30 days)")
    fig.add_scatter(x=forecast_df["date"],y=forecast_df["forecast"],mode="lines",name="Forecast")
    st.plotly_chart(fig,True)
    fig.update_layout(
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=40,r=40,t=60,b=40)
    )

    


    forecast_days=st.slider("Forecast Days",7,90,30)
    ts=sample_df.groupby("date")["units_sold"].sum()
    st.line_chart(ts)
    st.info(f"Forecasting next {forecast_days} days ")

# PAGE 4

elif page=="Pricing & Revenue Insights":

    sample_df=filtered_df.sample(200,random_state=42)

    st.subheader("Pricing & Revenue Insights")
    st.divider()
    st.write("Price vs Units Sold (Season-wise)")
    st.plotly_chart(px.scatter(sample_df,x="price",y="units_sold",color="season"),True)
    
    st.write("Discount % vs Units Sold (Day-wise)")
    st.plotly_chart(px.scatter(sample_df,x="discount_pct",y="units_sold",color="day_of_week"),True)

    st.write("Revenue over time (Season-wise)")
    rev_time=sample_df.groupby(["date","season"])["revenue"].sum().reset_index()
    st.plotly_chart(px.line(rev_time,x="date",y="revenue",color="season"),True)

    st.write("Inventory Level vs Units Sold")
    st.plotly_chart(px.scatter(sample_df,x="inventory_level",y="units_sold"),True)





