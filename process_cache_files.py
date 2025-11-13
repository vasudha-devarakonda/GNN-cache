import pandas as pd
import glob

# Find all relevant CSV files
csv_files = glob.glob("cache_analysis*.csv")

with pd.ExcelWriter("cache_analysis_summary.xlsx", engine="openpyxl") as writer:
    for file in csv_files:
        # Read all lines
        with open(file, 'r') as f:
            lines = f.readlines()

        # Split the file into tables whenever we see the header
        header_line = "hit_rate,cache_utilization,cache_count,replacement(%)"
        tables = []
        current_table = []

        for line in lines:
            if line.strip() == header_line:
                if current_table:
                    tables.append(current_table)
                current_table = [line]  # start new table with header
            else:
                current_table.append(line)
        if current_table:
            tables.append(current_table)  # add last one

        dfs = []
        for t in tables:
            # Split into columns and rows
            columns = [col.strip() for col in t[0].strip().split(",")]
            rows = [x.strip().split(",") for x in t[1:] if x.strip()]

            df = pd.DataFrame(rows, columns=columns)

            # Convert numeric columns
            for col in ['hit_rate', 'cache_utilization', 'cache_count','replacement(%)']:
                try:
                    df[col] = df[col].astype(float)
                except Exception:
                    pass

            dfs.append(df)

        # Sheet name (truncate to 31 chars for Excel limit)
        sheet_name = file.replace(".csv", "")[:31]

        # Write the first table (dynamic)
        dfs[0].to_excel(writer, sheet_name=sheet_name, startrow=0, startcol=0, index=False)

        # If there’s a second (static) table, write it beside the first
        if len(dfs) > 1:
            dfs[1].to_excel(
                writer,
                sheet_name=sheet_name,
                startrow=0,
                startcol=len(dfs[0].columns) + 3,  # 3-column gap
                index=False
            )

print("✅ Done! Created cache_analysis_summary.xlsx")
