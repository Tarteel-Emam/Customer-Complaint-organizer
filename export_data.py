import pandas as pd
import requests
import io

print("Downloading and processing dataset to export...")

# URL for Bitext Customer Support Dataset
DATASET_URL = "https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/main/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"

# Download
response = requests.get(DATASET_URL)
bitext_df = pd.read_csv(io.StringIO(response.content.decode('utf-8')))

# Mapping
intent_mapping = {
    'check_refund_policy': 'Refund',
    'get_refund': 'Refund',
    'track_refund': 'Refund',
    'delivery_options': 'Delivery issue',
    'delivery_period': 'Delivery issue',
    'shipping_address': 'Delivery issue',
    'track_shipping': 'Delivery issue',
    'check_estimated_delivery': 'Delivery issue',
    'create_account': 'Technical issue',
    'delete_account': 'Technical issue',
    'edit_account': 'Technical issue',
    'recover_password': 'Technical issue',
    'registration_problems': 'Technical issue',
    'switch_account': 'Technical issue',
    'payment_issue': 'Technical issue',
    'check_payment_methods': 'Technical issue',
    'newsletter_subscription': 'Technical issue',
}

labeled_data = []
for _, row in bitext_df.iterrows():
    if row['intent'] in intent_mapping:
        labeled_data.append((row['instruction'], intent_mapping[row['intent']]))
            
df_large = pd.DataFrame(labeled_data, columns=["text", "label"])

# Manual data
manual_data = [
    ("I want a refund for the item clearly not as described.", "Refund"),
    ("Please process my money back, the service was terrible.", "Refund"),
    ("I was overcharged on my last bill and want a refund.", "Refund"),
    ("My package hasn't arrived yet and it's been a week.", "Delivery issue"),
    ("I received someone else's order.", "Delivery issue"),
    ("The app keeps crashing when I try to login.", "Technical issue"),
    ("I can't reset my password, the link is broken.", "Technical issue"),
    ("The screen on my new phone is flickering.", "Product defect"),
    ("The blender started smoking after one use.", "Product defect"),
    ("There is a scratch on the lens of the camera.", "Product defect"),
    ("The zipper on the jacket is stuck and won't move.", "Product defect"),
    ("Battery life is extremely short, possibly defective.", "Product defect"),
    ("One of the legs of the table is shorter than the others.", "Product defect"),
    ("The audio quality is distorted and crackling.", "Product defect"),
    ("The toy broke five minutes after opening.", "Product defect"),
    ("My headphones only work in one ear.", "Product defect"),
    ("The finish on the wood is peeling off.", "Product defect"),
    ("Buttons on the remote are unresponsive.", "Product defect"),
    ("The smart watch won't charge anymore.", "Product defect"),
    ("The fabric started tearing at the seams.", "Product defect"),
    ("This appliance makes a loud grinding noise.", "Product defect"),
    ("The colors on the print are completely wrong.", "Product defect"),
    ("It arrived broken in pieces.", "Product defect"),
    ("The material feels cheap and ripped immediately.", "Product defect"),
    ("Defective unit, does not turn on.", "Product defect"),
    ("Malfunctioned within the warranty period.", "Product defect"),
    ("Missing parts and screws.", "Product defect"),
]

# Boost manual data
manual_data_boosted = manual_data * 50 
df_manual = pd.DataFrame(manual_data_boosted, columns=["text", "label"])

# Combine
df_final = pd.concat([df_large, df_manual], ignore_index=True)

# Save to CSV
output_file = "dataset_preview.csv"
df_final.to_csv(output_file, index=False)
print(f"Dataset exported to {output_file} with {len(df_final)} columns.")
print(df_final.head(10))
