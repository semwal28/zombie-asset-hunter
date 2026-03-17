import pandas as pd

# 1. Load your original data and your 'Hunter' report
df = pd.read_csv('C:\\Users\\semwa\\zombie-asset-hunter\\data\\cloud_dataset.csv')
report = pd.read_csv('C:\\Users\\semwa\\zombie-asset-hunter\\data\\zombie_report.csv')

# 2. Extract the actual data for those 705 suspicious sequences
zombie_details = []

for idx in report['Sequence_ID']:
    # Get the 30-minute window for this specific flag
    window = df.iloc[idx : idx + 30]
    
    avg_cpu = window['CPU_Usage'].mean()
    avg_mem = window['Memory_Usage'].mean()
    
    # Conclusion Logic
    if avg_cpu < 10:
        status = "TRUE ZOMBIE (Waste)"
    elif avg_mem > 80 and avg_cpu < 5:
        status = "FROZEN ASSET (Error)"
    else:
        status = "ACTIVE ANOMALY (Investigate)"
        
    zombie_details.append({
        'Sequence_ID': idx,
        'Avg_CPU': round(avg_cpu, 2),
        'Avg_Mem': round(avg_mem, 2),
        'Conclusion': status
    })

# 3. Create the Final Audit Report
final_audit = pd.DataFrame(zombie_details)
print(final_audit['Conclusion'].value_counts())

# Save this for the IT Manager
final_audit.to_csv('C:\\Users\\semwa\\zombie-asset-hunter\\data\\final_it_audit.csv', index=False)