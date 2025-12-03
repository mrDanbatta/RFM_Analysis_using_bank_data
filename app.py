import streamlit as st
import pandas as pd
from data_preprocessor import fetch_data, preprocess_data, calculate_rfm_metrics
from rfm_analyser import calculate_rfm_scores, prepare_for_clustering
from clustering_engine import apply_clustering, assign_cluster_names
from visualisation import generate_cluster_profiles, plot_segmentation_distribution, plot_rfm_comparison, plot_segment_sizes, plot_segment_revenue_percentage
import openai
from dotenv import load_dotenv
load_dotenv(override=True)
import os

def main():
    st.set_page_config(
        page_title="Bank Trust Customer Segmentation",
        page_icon="🏦",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    st.title("🏦 Bank Trust Customer Segmentation Dashboard")
    st.markdown("""
    This dashboard automatically performs RFM Analysis, Clustering and Visualisation
    for Bank Trust customers on their transaction data.
    """)

    # Run the analysis pipeline
    raw_data = fetch_data('Data/Bank_Trust_Dataset.csv')
    proccessed_data = preprocess_data(raw_data)

    rfm_data = calculate_rfm_metrics(proccessed_data)

    #calculate RFM scores
    rfm_data = calculate_rfm_scores(rfm_data)

    rfm_scaled_df = prepare_for_clustering(rfm_data)

    #Apply clustering
    cluster_analysis, rfm_data, _ = apply_clustering(rfm_scaled_df, rfm_data)
    clustered_data = assign_cluster_names(rfm_data, cluster_analysis)

    cluster_profiles = generate_cluster_profiles(clustered_data)

    #Create tabs for visualisations
    tab1, tab2, tab3 = st.tabs(["RFM Visualisations", "Customer Category", "Recomendation"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.pyplot(plot_segmentation_distribution(clustered_data))
            st.pyplot(plot_rfm_comparison(cluster_profiles))
        with col2:
            st.pyplot(plot_segment_sizes(cluster_profiles))
            st.pyplot(plot_segment_revenue_percentage(clustered_data))

    with tab2:
        def get_segmented_customers(rfm_df):
            base_columns = [
                'CustomerID', 'Recency', 'Frequency', 'Monetary',
                'R_Score', 'F_Score', 'M_Score', 'RFM_Score',
                'Cluster', 'Cluster_Name'
            ]
            available_columns = [col for col in base_columns if col in rfm_df.columns]
            segmented_customers = rfm_df[available_columns].copy()
            segmented_customers.sort_values(by=['Cluster', 'Monetary'], ascending=[True, False], inplace=True)
            segmented_customers.reset_index(drop=True, inplace=True)
            return segmented_customers
        
        segmented_df = get_segmented_customers(clustered_data)
        st.dataframe(segmented_df)

        csv_data = segmented_df.to_csv(index=False)
        st.download_button(
            label="Download Segmented Customers as CSV",
            data=csv_data,
            file_name='rfm_segmented_customers.csv',
            mime='text/csv'
        )

    with tab3:
        st.subheader("Recomendations")
        prompt = f"""
        Based on this RFM cluster data
        {cluster_profiles.to_dict()}.

        Give recomendations to improve customer retention, and engagement.
        """

        client = openai.OpenAI(
            api_key=os.getenv("api_key"),
            base_url="https://api.groq.com/openai/v1"
        )
        response = client.responses.create(
            model = "openai/gpt-oss-120b",
            # model = "gpt-4.1",
            input = prompt,
        )

        st.markdown(response.output_text)

if __name__ == "__main__":
    main()

    
