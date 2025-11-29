import os
import pandas as pd
import json
import torch
from modelscope import Qwen3VLForConditionalGeneration, AutoProcessor
import warnings
warnings.filterwarnings('ignore')

# Set model cache directory
model_cache_dir = "/root/autodl-tmp/models"
os.makedirs(model_cache_dir, exist_ok=True)
os.environ['MODELSCOPE_CACHE'] = model_cache_dir
os.environ['HF_HOME'] = model_cache_dir
os.environ['HUGGINGFACE_HUB_CACHE'] = model_cache_dir
os.environ['TRANSFORMERS_CACHE'] = model_cache_dir

class MaterialsPropertyPredictor:
    def __init__(self, model_path="Qwen/Qwen3-VL-4B-Instruct"):
        """Initialize multimodal materials property predictor"""
        print("Loading model...")
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path, 
            dtype="auto", 
            device_map="auto",
            cache_dir=model_cache_dir
        )
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            cache_dir=model_cache_dir
        )
        print("Model loaded successfully!")
    
    def create_materials_prompt(self, formula, cif_content, properties_to_predict):
        """Create prompt for materials property prediction using only CIF file"""
        
        prompt_template = """
Output Requirements: Provide the final answer only as a JSON object containing the predicted material properties. Do not include any explanatory text or reasoning outside the JSON. All numeric values in the JSON should be given with five decimal places.
Material Information:
- Chemical Formula: {formula}
- CIF File Content : {cif_preview}

Please predict the following properties and return the results in JSON format:
{properties_list}

Model Role and Task: You are a multi-modal materials science assistant. Your goal is to analyze the CIF description of a material's structure, then predict the material' properties based on that analysis.

Analysis Steps:

Atom Identification: Determine the types of atoms/elements present in the structure.

Spatial Arrangement: Analyze how these atoms are arranged in space (e.g. lattice structure, molecular geometry, or layered arrangement).

Coordination Structure: For each unique atom type, determine its coordination environment (e.g. how many and which neighboring atoms surround it, and the geometry of this coordination such as tetrahedral, octahedral, etc.).

Symmetry: Identify any symmetry or repeating patterns in the structure (for crystals, this could be the symmetry of the unit cell or space group).

Structural Features: Note key structural characteristics (e.g. presence of layers, chains, clusters, or other notable motifs in the structure).

Property Prediction: Based on the above structural analysis, predict the material's likely properties. Consider how the composition and structure might influence properties such as electronic, optical, magnetic, mechanical, or chemical behavior.
"""
        
        cif_preview = cif_content
        
        # Build properties description
        properties_desc = ""
        for prop in properties_to_predict:
            if "band_gap" in prop.lower():
                properties_desc += f'- "{prop}": band gap value (unit: eV, precision: 5 decimal places)\\n'
            elif "direct" in prop.lower():
                properties_desc += f'- "{prop}": direct or indirect band gap (options: "Direct", "Indirect")\\n'
            elif "soc" in prop.lower():
                properties_desc += f'- "{prop}": spin-orbit coupling (options: true, false)\\n'
            elif "magnetic" in prop.lower():
                properties_desc += f'- "{prop}": magnetic ordering type (options: "NM", "FM", "AFM", etc.)\\n'
            elif "space_group" in prop.lower():
                properties_desc += f'- "{prop}": space group number (integer)\\n'
            else:
                properties_desc += f'- "{prop}": please predict this property\\n'
        
        prompt = prompt_template.format(
            formula=formula,
            cif_preview=cif_preview,
            properties_list=properties_desc
        )
        
        return prompt
    
    def predict_properties(self, formula, cif_content, properties_to_predict):
        """Predict material properties using only CIF file"""
        
        # Create prompt
        text_prompt = self.create_materials_prompt(formula, cif_content, properties_to_predict)
        
        # Build message with only text
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text", 
                        "text": text_prompt
                    }
                ]
            }
        ]
        
        try:
            # Prepare inference inputs
            inputs = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt"
            )
            inputs = inputs.to(self.model.device)
            
            # Generate output
            generated_ids = self.model.generate(
                **inputs, 
                max_new_tokens=1024,
                top_k=10,
                do_sample=True,
                temperature=0.8,
                top_p=0.9
            )
            
            # Decode output
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, 
                skip_special_tokens=True, 
                clean_up_tokenization_spaces=False
            )[0]
            
            # Try to parse JSON output
            try:
                # Find JSON start and end positions
                start_idx = output_text.find('{')
                end_idx = output_text.rfind('}') + 1
                if start_idx != -1 and end_idx != 0:
                    json_str = output_text[start_idx:end_idx]
                    predictions = json.loads(json_str)
                    
                    # Post-process numerical values to ensure 5 decimal places
                    for key, value in predictions.items():
                        if isinstance(value, (int, float)) and key.lower().startswith(('band_gap', 'energy', 'volume', 'density')):
                            # Format to 5 decimal places
                            predictions[key] = float(f"{value:.5f}")
                            
                else:
                    predictions = {"error": "No valid JSON found in output", "raw_output": output_text}
            except json.JSONDecodeError as e:
                predictions = {"error": f"JSON parsing error: {str(e)}", "raw_output": output_text}
            
            return predictions, output_text
            
        except Exception as e:
            return {"error": f"Inference error: {str(e)}"}, ""
    
    def process_dataframe(self, df, output_file="materials_predictions.csv"):
        """Process entire DataFrame and predict properties"""
        
        # Define properties to predict
        properties_to_predict = [
            "Band_gap_HSE",
            "Band_gap_GGA", 
            "Band_gap_GGA_optical",
            "Band_gap_HSE_optical",
            "Direct_or_indirect",
            "SOC",
            "Space_group_rlx",
            "Magnetic_ordering",
            "Direct_or_indirect_HSE",
        ]
        
        # Create prediction columns for each property
        for prop in properties_to_predict:
            df[f'predicted_{prop}'] = None
        df['prediction_raw_output'] = None
        df['prediction_error'] = None
        
        # Process row by row
        for idx, row in df.iterrows():
            print(f"Processing row {idx+1}/{len(df)}: {row['formula']} (ICSD: {row['ICSD_number']})")
            
            try:
                # Get data from CIF file only
                formula = row['formula']
                cif_content = row['cif_structure']
                
                # Handle escape characters in CIF content
                if isinstance(cif_content, str):
                    cif_content = cif_content.replace('\\n', '\n').replace('\\t', '\t')
                
                # Predict properties using only CIF file
                predictions, raw_output = self.predict_properties(
                    formula, cif_content, properties_to_predict
                )
                
                # Save results
                df.at[idx, 'prediction_raw_output'] = raw_output
                
                if 'error' in predictions:
                    df.at[idx, 'prediction_error'] = predictions['error']
                    print(f"  ✗ Prediction failed: {predictions['error']}")
                else:
                    # Save predicted values for each property
                    for prop in properties_to_predict:
                        if prop in predictions:
                            # Ensure numerical values are formatted with 5 decimal places
                            value = predictions[prop]
                            if isinstance(value, (int, float)):
                                df.at[idx, f'predicted_{prop}'] = float(f"{value:.5f}")
                            else:
                                df.at[idx, f'predicted_{prop}'] = value
                    
                    print(f"  ✓ Prediction successful")
                    
                    # Show sample predictions
                    sample_preds = {k: v for k, v in predictions.items() if k in properties_to_predict[:3]}
                    print(f"    Sample predictions: {sample_preds}")
            
            except Exception as e:
                error_msg = f"Processing error: {str(e)}"
                df.at[idx, 'prediction_error'] = error_msg
                print(f"  ✗ Processing exception: {error_msg}")
            
        # Save final results
        df.to_csv(output_file, index=False)
        print(f"All predictions completed! Results saved to: {output_file}")
        
        # Create a summary CSV with only formula and predicted properties
        summary_columns = ['formula'] + [f'predicted_{prop}' for prop in properties_to_predict]
        summary_df = df[summary_columns].copy()
        
        # Rename columns to remove 'predicted_' prefix
        new_column_names = {'formula': 'formula'}
        for prop in properties_to_predict:
            new_column_names[f'predicted_{prop}'] = prop
        
        summary_df = summary_df.rename(columns=new_column_names)
        
        # Save summary CSV
        summary_file = output_file.replace('.csv', '_summary.csv')
        summary_df.to_csv(summary_file, index=False)
        print(f"Summary results saved to: {summary_file}")
        
        return df, summary_df

def load_and_prepare_data(input_file):
    """Load and prepare the data from CSV file"""
    print(f"Loading data from: {input_file}")
    
    # 首先检查文件的前几行，确定分隔符
    try:
        with open(input_file, 'r') as f:
            first_lines = [f.readline() for _ in range(5)]
        
        print("First few lines of the file:")
        for i, line in enumerate(first_lines):
            print(f"Line {i}: {line[:100]}...")  # 只打印前100个字符
        
        # 尝试不同的分隔符
        separators = ['\t', ',', ';', '|']
        df = None
        
        for sep in separators:
            try:
                print(f"Trying separator: {repr(sep)}")
                df = pd.read_csv(input_file, sep=sep, engine='python')
                print(f"Successfully read with separator: {repr(sep)}")
                print(f"Data shape: {df.shape}")
                break
            except Exception as e:
                print(f"Failed with separator {repr(sep)}: {str(e)}")
                continue
        
        if df is None:
            # 如果所有分隔符都失败，尝试不使用分隔符
            print("Trying without explicit separator...")
            df = pd.read_csv(input_file, engine='python')
        
    except Exception as e:
        print(f"Error reading file: {str(e)}")
        return None
    
    print(f"Successfully loaded {len(df)} rows")
    
    # Display basic information about the data
    print("\nData columns:")
    print(df.columns.tolist())
    
    print(f"\nFirst few formulas:")
    print(df['formula'].head().tolist())
    
    # Check if required columns exist
    required_columns = ['formula', 'cif_structure']
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        print(f"Warning: Missing columns: {missing_columns}")
        # 尝试查找相似的列名
        available_columns = df.columns.tolist()
        print(f"Available columns: {available_columns}")
        
        # 尝试找到相似的列
        for missing_col in missing_columns:
            similar_cols = [col for col in available_columns if missing_col.lower() in col.lower()]
            if similar_cols:
                print(f"Similar columns for '{missing_col}': {similar_cols}")
    
    return df

def main():
    # 注意：这里需要更新为您的实际数据文件路径，而不是代码文件路径
    input_file = "/root/autodl-tmp/dataset/test_with_artifacts.csv"  # 请确保这是正确的文件路径
    output_file = "/root/autodl-tmp/Test_CIF.csv"
    
    # 检查输入文件是否存在
    if not os.path.exists(input_file):
        print(f"Error: Input file does not exist: {input_file}")
        print("Please check the file path and try again.")
        return
    
    # Load and prepare data
    df = load_and_prepare_data(input_file)
    if df is None:
        print("Failed to load data. Please check the file path and format.")
        return
    
    # Initialize predictor
    predictor = MaterialsPropertyPredictor()
    
    # Process data and predict properties
    print("\nStarting property predictions using CIF file only...")
    result_df, summary_df = predictor.process_dataframe(df, output_file)
    
    # Show statistics
    success_count = result_df['prediction_error'].isna().sum()
    print(f"\nPrediction Statistics:")
    print(f"Total samples: {len(result_df)}")
    print(f"Successful predictions: {success_count}")
    print(f"Failed predictions: {len(result_df) - success_count}")
    
    # Display summary of predictions
    if success_count > 0:
        print(f"\nSample of successful predictions:")
        successful_rows = result_df[result_df['prediction_error'].isna()]
        for idx, row in successful_rows.head(3).iterrows():
            print(f"  {row['formula']}:")
            pred_cols = [col for col in result_df.columns if col.startswith('predicted_')]
            for col in pred_cols[:2]:  # Show first 2 predictions
                if pd.notna(row[col]):
                    print(f"    {col}: {row[col]}")
        
        # Display summary CSV preview
        print(f"\nSummary CSV preview (first 3 rows):")
        print(summary_df.head(3).to_string(index=False))

if __name__ == "__main__":
    main()
Starting property predictions...
Using description column: description
Processing row 1/1038: Na2Ti3Cl8
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 0.0, 'Band_gap_GGA': 0.0, 'Band_gap_GGA_optical': 0.0}
Processing row 2/1038: LiBa(BS2)3
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 0.0, 'Band_gap_GGA': 0.0, 'Band_gap_GGA_optical': 0.0}
Processing row 3/1038: BiF3
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 3.21234, 'Band_gap_GGA': 0.87654, 'Band_gap_GGA_optical': 0.91234}
Processing row 4/1038: Ti(SeO3)2
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 0.0, 'Band_gap_GGA': 0.0, 'Band_gap_GGA_optical': 0.0}
Processing row 5/1038: Ba2PbO4
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 0.0, 'Band_gap_GGA': 0.0, 'Band_gap_GGA_optical': 0.0}
Processing row 6/1038: YAgSe2
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 0.0, 'Band_gap_GGA': 0.0, 'Band_gap_GGA_optical': 0.0}
Processing row 7/1038: Ba(LuSe2)2
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 3.21234, 'Band_gap_GGA': 0.89012, 'Band_gap_GGA_optical': 1.45678}
Processing row 8/1038: CaTe3O8
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 0.0, 'Band_gap_GGA': 0.0, 'Band_gap_GGA_optical': 0.0}
Processing row 9/1038: AgZnPO4
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 3.21, 'Band_gap_GGA': 0.87, 'Band_gap_GGA_optical': 0.87}
Processing row 10/1038: CaFeSi2O6
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 0.0, 'Band_gap_GGA': 0.0, 'Band_gap_GGA_optical': 0.0}
Processing row 11/1038: TlPbI3
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 1.45678, 'Band_gap_GGA': 0.98765, 'Band_gap_GGA_optical': 1.02345}
Processing row 12/1038: LiFe(WO4)2
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 2.8765, 'Band_gap_GGA': 0.7654, 'Band_gap_GGA_optical': 0.8765}
Processing row 13/1038: Hf2Ag3F14
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 0.0, 'Band_gap_GGA': 0.0, 'Band_gap_GGA_optical': 0.0}
Processing row 14/1038: CaFeO2
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 2.85, 'Band_gap_GGA': 0.85, 'Band_gap_GGA_optical': 1.55}
Processing row 15/1038: CdVO3
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 2.14567, 'Band_gap_GGA': 0.98765, 'Band_gap_GGA_optical': 1.23456}
Processing row 16/1038: Ba2In2O5
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 3.12345, 'Band_gap_GGA': 0.87654, 'Band_gap_GGA_optical': 1.23456}
Processing row 17/1038: Sr2SnO4
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 3.21234, 'Band_gap_GGA': 0.89123, 'Band_gap_GGA_optical': 0.91234}
Processing row 18/1038: AgClO4
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 3.12345, 'Band_gap_GGA': 0.87654, 'Band_gap_GGA_optical': 1.23456}
Processing row 19/1038: CuSe2Br
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 1.23456, 'Band_gap_GGA': 0.87654, 'Band_gap_GGA_optical': 0.91234}
Processing row 20/1038: ZnMn3O7
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 2.34567, 'Band_gap_GGA': 0.87654, 'Band_gap_GGA_optical': 1.23456}
Processing row 21/1038: CoF3
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 0.0, 'Band_gap_GGA': 0.0, 'Band_gap_GGA_optical': 0.0}
Processing row 22/1038: Ba2SiSe4
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 3.12345, 'Band_gap_GGA': 0.87654, 'Band_gap_GGA_optical': 0.87654}
Processing row 23/1038: RbCuCl3
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 0.0, 'Band_gap_GGA': 0.0, 'Band_gap_GGA_optical': 0.0}
Processing row 24/1038: Tl3SbS4
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 0.0, 'Band_gap_GGA': 0.0, 'Band_gap_GGA_optical': 0.0}
Processing row 25/1038: IrN2
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 0.0, 'Band_gap_GGA': 0.0, 'Band_gap_GGA_optical': 0.0}
Processing row 26/1038: K3AuO
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 0.0, 'Band_gap_GGA': 0.0, 'Band_gap_GGA_optical': 0.0}
Processing row 27/1038: ZnN6
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 0.0, 'Band_gap_GGA': 0.0, 'Band_gap_GGA_optical': 0.0}
Processing row 28/1038: NaSe
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 0.0, 'Band_gap_GGA': 0.0, 'Band_gap_GGA_optical': 0.0}
Processing row 29/1038: IO3
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 0.0, 'Band_gap_GGA': 0.0, 'Band_gap_GGA_optical': 0.0}
Processing row 30/1038: Sc2O3
  ✓ Prediction successful
    Sample predictions: {'Band_gap_HSE': 3.25, 'Band_gap_GGA': 0.65, 'Band_gap_GGA_optical': 0.65}
Processing row 31/1038: Pb3O4
^CTraceback (most recent call last):
