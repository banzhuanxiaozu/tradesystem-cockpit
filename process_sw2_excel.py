
import pandas as pd
import os

def process_excel(input_file, output_file):
    try:
        xls = pd.ExcelFile(input_file)
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            processed_any = False
            for sheet_name in xls.sheet_names:
                df = pd.read_excel(xls, sheet_name=sheet_name)
                
                # Check if the sheet has at least 3 columns (Date, Sector, Indicator1...)
                if len(df.columns) < 3:
                    print(f"Skipping sheet '{sheet_name}': Not enough columns (needs at least 3).")
                    continue
                
                # Assume first column is Date, second is Sector
                date_col = df.columns[0]
                sector_col = df.columns[1]
                
                # Check if the second column looks like a sector column (string type usually)
                # We can't be 100% sure without more data, but the requirement implies 
                # "horizontal is industry, vertical is date".
                if df[sector_col].dtype != 'object' and not pd.api.types.is_string_dtype(df[sector_col]):
                     print(f"Skipping sheet '{sheet_name}': Column '{sector_col}' is not string type (likely not Sector data).")
                     continue

                if df[sector_col].nunique() <= 1:
                     print(f"Warning for sheet '{sheet_name}': '{sector_col}' has only 1 unique value. Proceeding anyway but might not be sector data.")

                print(f"Processing sheet '{sheet_name}'...")
                
                # Iterate over the remaining columns (indicators)
                for indicator_col in df.columns[2:]:
                    print(f"  Processing indicator: {indicator_col}")
                    
                    # Pivot the table
                    # Index: Date, Columns: Sector, Values: Indicator
                    try:
                        pivoted_df = df.pivot(index=date_col, columns=sector_col, values=indicator_col)
                        
                        # Sort index (dates) descending as is common in financial data, or ascending?
                        # User didn't specify, but usually time series are preferred sorted.
                        # Let's sort ascending by date for consistency.
                        pivoted_df.sort_index(inplace=True)
                        
                        # Remove time component from index if it's datetime
                        if pd.api.types.is_datetime64_any_dtype(pivoted_df.index):
                            pivoted_df.index = pivoted_df.index.strftime('%Y-%m-%d')

                        # Sheet name limit is 31 chars in Excel.
                        safe_sheet_name = indicator_col[:31]
                        
                        # Write to new sheet
                        pivoted_df.to_excel(writer, sheet_name=safe_sheet_name)
                        processed_any = True
                    except Exception as e:
                        print(f"  Error pivoting {indicator_col} in {sheet_name}: {e}")
            
            if not processed_any:
                print("No sheets were processed.")
            else:
                print(f"Successfully created {output_file}")

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    input_path = 'sw2_growth_scores_composite_2015.xlsx'
    output_path = 'processed_sw2_growth_scores_composite_2015.xlsx'
    
    if os.path.exists(input_path):
        process_excel(input_path, output_path)
    else:
        print(f"Input file not found: {input_path}")
