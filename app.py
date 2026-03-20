import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Canteen Dashboard", layout="wide")

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
}
div[data-testid="stMetric"] {
    background-color: #1C1F26;
    padding: 15px;
    border-radius: 12px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIMPLE LOGIN ----------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

def login():
    st.title("🔐 Login Page")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == "admin" and password == "123":
            st.session_state.logged_in = True
            st.success("Login successful ✅")
        else:
            st.error("Invalid credentials ❌")

if not st.session_state.logged_in:
    login()
    st.stop()

# ---------------- HEADER ----------------
st.title("🍽️ Canteen Food Demand Dashboard")
st.write("Analyze food demand using K-Means clustering")

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader("📂 Upload Dataset", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    # ---------------- KPI CARDS ----------------
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("🍔 Items", len(data))
    col2.metric("💰 Avg Price", round(data['Price'].mean(), 2))
    col3.metric("📦 Orders", int(data['Orders'].sum()))
    col4.metric("⭐ Avg Rating", round(data['Rating'].mean(), 2))

    st.divider()

    # ---------------- CLUSTERING ----------------
    X = data[['Price','Orders','Rating']]

    k = st.slider("Select Clusters", 2, 6, 3)

    kmeans = KMeans(n_clusters=k)
    data['Cluster'] = kmeans.fit_predict(X)

    # ---------------- TABS ----------------
    tab1, tab2, tab3 = st.tabs(["📊 Dashboard", "📋 Data", "📥 Export"])

    # ---------------- DASHBOARD TAB ----------------
    with tab1:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📊 Cluster Visualization")
            fig, ax = plt.subplots()
            ax.scatter(data['Price'], data['Orders'], c=data['Cluster'])
            ax.set_xlabel("Price")
            ax.set_ylabel("Orders")
            st.pyplot(fig)

        with col2:
            st.subheader("📈 Orders Distribution")
            st.bar_chart(data.set_index('Food')['Orders'])

        st.divider()

        # ---------------- SMART INSIGHTS ----------------
        st.subheader("🧠 Smart Insights")

        top_food = data.loc[data['Orders'].idxmax()]
        low_food = data.loc[data['Orders'].idxmin()]

        col1, col2 = st.columns(2)

        with col1:
            st.success(f"🔥 Most Popular: {top_food['Food']} ({top_food['Orders']} orders)")

        with col2:
            st.warning(f"❄️ Least Popular: {low_food['Food']}")

    # ---------------- DATA TAB ----------------
    with tab2:
        st.subheader("📋 Full Dataset")
        st.dataframe(data)

    # ---------------- EXPORT TAB ----------------
    with tab3:
        csv = data.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Download Results", csv, "clustered_data.csv", "text/csv")