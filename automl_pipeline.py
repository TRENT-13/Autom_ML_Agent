#it depends what model we are going to use, i have tried to use gpt-4o-mini and mistral-7b-instruct model that was running locally 
# mistral-7b-instruct model was not working properly so i have switched to gpt-4o-mini
# if you use more strong model result will be better
import io
import json
import os
import re
import sys
import operator
from pathlib import Path
from typing import Any, Dict, List, TypedDict, Annotated

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

# defining states
class AgentState(TypedDict):
    messages: Annotated[List[Any], operator.add]
    dataframe: pd.DataFrame
    target_column: str
    cleaned_data_path: str
    engineered_data_path: str
    cleaning_summary: str
    engineering_summary: str
    model_metrics: Dict[str, float]
    model_code: str
    current_agent: str


def _load_llm() -> ChatOpenAI:
    load_dotenv()
    api_key = os.getenv("API_KEY")
    if not api_key:
        raise ValueError("Missing OPENAI_API_KEY in environment.")
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    return ChatOpenAI(model=model_name, api_key=api_key, temperature=0.0)


llm = _load_llm()


def _extract_json(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


def _should_save_logs() -> bool:
    return os.getenv("SAVE_AGENT_LOGS", "0").lower() in ("1", "true", "yes")


def _write_messages_log(messages: List[Any], path: str) -> None:
    if not _should_save_logs():
        return
    with open(path, "w", encoding="utf-8") as f:
        for msg in messages:
            msg_type = msg.__class__.__name__
            content = getattr(msg, "content", "")
            f.write(f"{msg_type}:\n{content}\n\n")


# Tool wrapper class to avoid DataFrame in function signatures, LangGraph limitation
class DataCleaningTools:
    def __init__(self, df: pd.DataFrame):
        self.df = df
    
    def inspect_metadata(self) -> str:
        """Get overview of dataset including shape, data types, and null counts."""
        info = f"Shape: {self.df.shape}\n\nData Types:\n{self.df.dtypes}\n\nNull Counts:\n{self.df.isnull().sum()}"
        return info
    
    def get_column_stats(self, col: str) -> Dict[str, Any]:
        """Get statistics for a specific column (numeric or categorical)."""
        df = self.df
        stats: Dict[str, Any] = {"column": col, "dtype": str(df[col].dtype)}
        stats["null_count"] = int(df[col].isnull().sum())
        stats["null_percentage"] = (stats["null_count"] / len(df)) * 100
        if pd.api.types.is_numeric_dtype(df[col]):
            stats["type"] = "numeric"
            stats["mean"] = float(df[col].mean())
            stats["median"] = float(df[col].median())
            stats["std"] = float(df[col].std())
            stats["min"] = float(df[col].min())
            stats["max"] = float(df[col].max())
            stats["q25"] = float(df[col].quantile(0.25))
            stats["q75"] = float(df[col].quantile(0.75))
        else:
            stats["type"] = "categorical"
            stats["unique_count"] = int(df[col].nunique())
            stats["cardinality_ratio"] = stats["unique_count"] / len(df)
            value_counts = df[col].value_counts().head(10)
            stats["top_values"] = value_counts.to_dict()
        return stats
    
    def impute_missing(self, col: str, strategy: str) -> str:
        """Impute missing values in a column using mean, median, or mode strategy."""
        df = self.df
        if strategy == "mean" and pd.api.types.is_numeric_dtype(df[col]):
            self.df[col] = df[col].fillna(df[col].mean())
        elif strategy == "median" and pd.api.types.is_numeric_dtype(df[col]):
            self.df[col] = df[col].fillna(df[col].median())
        elif strategy == "mode":
            mode_series = df[col].mode()
            if mode_series.empty:
                raise ValueError("Mode is empty; cannot impute.")
            self.df[col] = df[col].fillna(mode_series.iloc[0])
        else:
            raise ValueError("Invalid strategy or column type for imputation.")
        return f"Imputed '{col}' using {strategy}"
    
    def drop_column(self, col: str) -> str:
        """Remove a column from the dataset."""
        if col not in self.df.columns:
            raise ValueError(f"Column '{col}' not found in DataFrame")
        self.df = self.df.drop(columns=[col])
        return f"Dropped column '{col}'"

    
    def create_interaction(self, new_col: str, expression: str) -> str:
        """Create a new feature column using a mathematical expression.
        Expression must use df['column_name'] syntax, e.g., df['age'] / df['wage']
        """
        try:
            # Provide df reference in eval context
            df = self.df
            self.df[new_col] = eval(expression, {"df": df, "pd": pd, "np": np, "__builtins__": {}})
            return f"Created feature '{new_col}' using expression: {expression}"
        except Exception as e:
            return f"Failed to create interaction: {str(e)}. Use df['column'] syntax, e.g., df['age'] / df['wage']"
    
    def encode_categorical(self, col: str, method: str = "onehot") -> str:
        """Encode categorical variables using onehot or label encoding."""
        if col not in self.df.columns:
            return f"Column '{col}' not found. Already encoded or doesn't exist."
        
        if not pd.api.types.is_object_dtype(self.df[col]) and not pd.api.types.is_categorical_dtype(self.df[col]):
            return f"Column '{col}' is not categorical (dtype: {self.df[col].dtype})"
        
        if method == "onehot":
            encoded = pd.get_dummies(self.df[col], prefix=col, drop_first=True)
            self.df = pd.concat([self.df.drop(columns=[col]), encoded], axis=1)
            return f"One-hot encoded '{col}' into {len(encoded.columns)} columns"
        elif method == "label":
            self.df[col] = self.df[col].astype("category").cat.codes
            return f"Label encoded '{col}'"
        else:
            return "Method must be 'onehot' or 'label'"
    
    def correlation_analysis(self, target: str) -> Dict[str, float]:
        """Analyze correlation of features with target variable."""
        if target not in self.df.columns:
            raise ValueError(f"Target column '{target}' not found")
        df_copy = self.df.copy()
        if not pd.api.types.is_numeric_dtype(df_copy[target]):
            df_copy[target] = df_copy[target].astype("category").cat.codes
        numeric_cols = df_copy.select_dtypes(include=["number"]).columns.tolist()
        if target not in numeric_cols:
            return {}
        correlations = df_copy[numeric_cols].corrwith(df_copy[target]).drop(target)
        correlations_sorted = correlations.abs().sort_values(ascending=False)
        result = {
            col: float(correlations[col])
            for col in correlations_sorted.index
            if pd.notna(correlations[col])
        }
        return result
    
    def select_top_features(self, target: str, k: int) -> str:
        """Keep only top k most predictive features based on correlation."""
        correlations = self.correlation_analysis(target)
        if not correlations:
            return "No correlations found"
        top_features = list(correlations.keys())[:k]
        columns_to_keep = top_features + [target]
        self.df = self.df[columns_to_keep]
        return f"Selected top {k} features"

# define agent 1
def data_cleaner_agent(state: AgentState) -> AgentState:
    """Node 1: Data Cleaning Agent"""
    print("\n" + "="*70)
    print(" NODE 1: DATA CLEANING AGENT")
    print("="*70 + "\n")
    
    df_working = state["dataframe"].copy()
    tools = DataCleaningTools(df_working)
    action_log: List[str] = []

    def inspect_metadata() -> str:
        """Get overview of dataset including shape, data types, and null counts."""
        return tools.inspect_metadata()

    def get_column_stats(col: str) -> Dict[str, Any]:
        """Get statistics for a specific column (numeric or categorical)."""
        return tools.get_column_stats(col)

    def impute_missing(col: str, strategy: str) -> str:
        """Impute missing values in a column using mean, median, or mode strategy."""
        result = tools.impute_missing(col, strategy)
        action_log.append(f"Imputed {col} with {strategy}")
        return result

    def drop_column(col: str) -> str:
        """Remove a column from the dataset."""
        result = tools.drop_column(col)
        action_log.append(f"Dropped {col}")
        return result

    tools_list = [inspect_metadata, get_column_stats, impute_missing, drop_column]
    llm_with_tools = llm.bind_tools(tools_list)
    tool_map = {tool.__name__: tool for tool in tools_list}

    agent_prompt = f"""You are The Auditor, an expert data cleaning agent.

Your goal: Inspect the dataset and clean it using your professional judgment.

Available tools:
- inspect_metadata(df): Get overview of dataset
- get_column_stats(df, col): Analyze a specific column
- impute_missing(df, col, strategy): Fill missing values (strategies: 'mean', 'median', 'mode')
- drop_column(df, col): Remove a column

Instructions:
1. Start by inspecting the metadata ONCE to understand the dataset
2. Analyze suspicious columns (high missing values, potential IDs, etc.)
3. Use your judgment to decide:
   - Which columns to drop (and why)
   - Which columns to impute (and which strategy)
   - What constitutes "too many" missing values
   - What makes a column unusable

IMPORTANT: Don't call the same tool twice with the same arguments - you'll get the same result.

Explain your decisions briefly in 2-4 bullet points.
After cleaning, create a summary of what you did and why.

    Current dataset has {len(df_working.columns)} columns and {len(df_working)} rows.
    """

    max_attempts = 3
    best_summary = None
    
    for attempt in range(max_attempts):
        print(f"\n Data Cleaning Attempt {attempt + 1}/{max_attempts}")
        
        if attempt > 0:
            retry_prompt = f"""
Previous cleaning was not satisfactory. Please improve your approach:
- Re-inspect the data
- Address remaining quality issues
- Consider different strategies for handling missing values or problematic columns
"""
            messages: List[Any] = [HumanMessage(content=agent_prompt + retry_prompt)]
        else:
            messages: List[Any] = [HumanMessage(content=agent_prompt)]

        max_iterations = 3
        for iteration in range(max_iterations):
            response = llm_with_tools.invoke(messages)
            messages.append(response)

            if getattr(response, "content", ""):
                print(f"\n[Agent 1 Thoughts] {response.content[:200]}...")

            if not getattr(response, "tool_calls", None):
                break

            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                print(f"[Agent 1 Tool Call] {tool_name} {tool_args}")
                tool_fn = tool_map.get(tool_name)
                try:
                    if tool_fn is None:
                        result = f"Unknown tool: {tool_name}"
                    else:
                        result = tool_fn(**tool_args)
                except Exception as e:
                    result = f"Error executing {tool_name}: {str(e)}"
                print(f"[Agent 1 Tool Result] {str(result)[:100]}...")
                messages.append(
                    ToolMessage(
                        content=json.dumps(result, default=str),
                        tool_call_id=tool_call["id"],
                    )
                )

        summary_request = HumanMessage(
            content=f"""
Based on your cleaning actions:
{chr(10).join(action_log)}

Provide a structured JSON report with keys:
summary, findings, actions, final_shape, notes.
"""
        )
        messages.append(summary_request)
        summary_response = llm.invoke(messages)
        summary_json = _extract_json(summary_response.content)
        if not summary_json:
            summary_json = {
                "summary": summary_response.content.strip(),
                "findings": "",
                "actions": action_log,
                "final_shape": list(df_working.shape),
                "notes": "",
            }
        
        best_summary = summary_json
        
        # Let LLM decide if cleaning is acceptable
        evaluation_prompt = f"""
You are evaluating the quality of data cleaning work.

Cleaning Report:
{json.dumps(summary_json, indent=2)}

Actions Taken So Far:
{chr(10).join(action_log) if action_log else "No actions taken"}

Dataset After Cleaning:
- Shape: {tools.df.shape}
- Missing values: {tools.df.isnull().sum().sum()}
- Columns: {list(tools.df.columns)}

Consider:
- Were missing values properly handled? (If there are 0 missing values, accept)
- Is the dataset complete and usable?
- Is the dataset ready for feature engineering?


Respond with JSON only: {{"decision": "accept" or "retry", "reason": "brief explanation"}}
"""
        eval_response = llm.invoke([HumanMessage(content=evaluation_prompt)])
        decision = _extract_json(eval_response.content)
        
        if not decision:
            decision = {"decision": "accept", "reason": "Could not parse evaluation, accepting current result"}
        
        print(f"\n{'accept' if decision['decision'] == 'accept' else 'decline'} Evaluation: {decision['reason']}")
        
        if decision["decision"] == "accept":
            print(f"\nData cleaning accepted after {attempt + 1} attempt(s)!")
            break
        
        if attempt < max_attempts - 1:
            print(f"\n Retrying data cleaning...")
            # Don't clear action_log - keep history
        else:
            print(f"\n Max attempts reached. Using best available result.")
    
    summary_json = best_summary

    cleaned_path = "HW3/clean_data.csv"
    tools.df.to_csv(cleaned_path, index=False)

    with open("HW3/cleaning_report.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    _write_messages_log(messages, "HW3/agent1_log.txt")
    print(f"\n[Agent 1 Summary] {summary_json.get('summary', '')}")

    return {
        "messages": messages,
        "dataframe": tools.df,
        "cleaned_data_path": cleaned_path,
        "cleaning_summary": summary_json.get("summary", ""),
        "current_agent": "feature_engineer",
    }


def feature_engineer_agent(state: AgentState) -> AgentState:
    """Node 2: Feature Engineering Agent"""
    print("\n" + "="*70)
    print("NODE 2: FEATURE ENGINEERING AGENT")
    print("="*70 + "\n")
    
    df_working = pd.read_csv(state["cleaned_data_path"])
    target_col = state["target_column"]
    tools = DataCleaningTools(df_working)
    
    try:
        with open("cleaning_report.json", "r", encoding="utf-8") as f:
            cleaning_report = json.load(f)
    except Exception:
        cleaning_report = {}

    action_log: List[str] = []

    def create_interaction(new_col: str, expression: str) -> str:
        """Create a new feature column using a mathematical expression.
        Expression must use df['column_name'] syntax, e.g., df['age'] / df['wage']
        """
        result = tools.create_interaction(new_col, expression)
        if "Failed" not in result:
            action_log.append(f"Created {new_col} using {expression}")
        return result

    def encode_categorical(col: str, method: str = "onehot") -> str:
        """Encode categorical variables using onehot or label encoding.
        WARNING: After encoding, the original column will be removed!
        """
        result = tools.encode_categorical(col, method)
        if "not found" not in result.lower() and "not categorical" not in result.lower():
            action_log.append(f"Encoded {col} with {method}")
        return result

    def correlation_analysis(target: str) -> Dict[str, float]:
        """Analyze correlation of features with target variable."""
        result = tools.correlation_analysis(target)
        action_log.append(f"Correlation analysis with {target}")
        return result

    def select_top_features(target: str, k: int) -> str:
        """Keep only top k most predictive features based on correlation."""
        result = tools.select_top_features(target, int(k))
        action_log.append(f"Selected top {k} features")
        return result

    tools_list = [
        create_interaction,
        encode_categorical,
        correlation_analysis,
        select_top_features,
    ]
    llm_with_tools = llm.bind_tools(tools_list)
    tool_map = {tool.__name__: tool for tool in tools_list}

    agent_prompt = f"""You are The Architect, an expert feature engineering agent.

CONTEXT FROM PREVIOUS AGENT (Structured Report):
{json.dumps(cleaning_report, indent=2)}

Your goal: Maximize information density by creating meaningful features and selecting the most predictive ones.
You must create at least one new feature if it is reasonable to do so.

Current dataset:
- Shape: {tools.df.shape[0]} rows, {tools.df.shape[1]} columns
- Columns: {list(tools.df.columns)}
- Target variable: {target_col}

Available tools:
- create_interaction(new_col, expression): Create new features using df['col'] syntax
  Example: create_interaction('age_wage_ratio', "df['age'] / df['wage']")
- encode_categorical(col, method): Encode categorical variables ('onehot' or 'label')
  WARNING: After encoding, the original column is removed!
- correlation_analysis(target): Check feature correlations with target
- select_top_features(target, k): Keep only k most predictive features

Instructions:
1. FIRST: Identify which columns are categorical (object dtype) that need encoding
2. Encode categorical variables ONCE (they'll be removed after encoding)
3. AFTER encoding: Create interaction features using numeric columns with df['col'] syntax
4. Analyze correlations to understand feature importance
5. Select the most predictive features to avoid redundancy

IMPORTANT: 
- Use df['column_name'] syntax for create_interaction, e.g., df['age'] / df['wage']
- Don't try to encode the same column twice
- Check current columns before each action
"""

    max_attempts = 3
    best_summary = None
    
    for attempt in range(max_attempts):
        print(f"\nFeature Engineering Attempt {attempt + 1}/{max_attempts}")
        
        if attempt > 0:
            retry_prompt = f"""
Previous feature engineering was not satisfactory. Please improve:
- Create more meaningful interaction features
- Ensure all categorical variables are properly encoded
- Better feature selection based on correlations
- Check current columns: {list(tools.df.columns)}
"""
            messages: List[Any] = [HumanMessage(content=agent_prompt + retry_prompt)]
        else:
            messages: List[Any] = [HumanMessage(content=agent_prompt)]

        max_iterations = 3
        for iteration in range(max_iterations):
            response = llm_with_tools.invoke(messages)
            messages.append(response)

            if getattr(response, "content", ""):
                print(f"\n[Agent 2 Thoughts] {response.content[:200]}...")

            if not getattr(response, "tool_calls", None):
                break

            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                print(f"[Agent 2 Tool Call] {tool_name} {tool_args}")
                tool_fn = tool_map.get(tool_name)
                try:
                    if tool_fn is None:
                        result = f"Unknown tool: {tool_name}"
                    else:
                        result = tool_fn(**tool_args)
                except Exception as e:
                    result = f"Error executing {tool_name}: {str(e)}"
                print(f"[Agent 2 Tool Result] {str(result)[:100]}...")
                messages.append(
                    ToolMessage(
                        content=json.dumps(result, default=str),
                        tool_call_id=tool_call["id"],
                    )
                )

        summary_request = HumanMessage(
            content=f"""
Based on your feature engineering actions:
{chr(10).join(action_log)}

Provide a structured JSON report with keys:
summary, created_features, encoding, correlations, selected_features, notes.
"""
        )
        messages.append(summary_request)
        summary_response = llm.invoke(messages)
        summary_json = _extract_json(summary_response.content)
        if not summary_json:
            summary_json = {
                "summary": summary_response.content.strip(),
                "created_features": "",
                "encoding": "",
                "correlations": "",
                "selected_features": "",
                "notes": "",
            }
        
        best_summary = summary_json
        
        # Let LLM decide if feature engineering is acceptable
        evaluation_prompt = f"""
You are evaluating the quality of feature engineering work.

Engineering Report:
{json.dumps(summary_json, indent=2)}

Actions Taken So Far:
{chr(10).join(action_log) if action_log else "No actions yet"}

Dataset After Engineering:
- Shape: {tools.df.shape}
- Columns: {list(tools.df.columns)}
- Target: {target_col}

Consider:
- Were meaningful features created? (If yes, accept even if not perfect)
- Are categorical variables properly encoded? (If already encoded, that's good)
- Did correlation analysis run? (Optional but helpful)
- Is the dataset ready for model training with numeric features?

IMPORTANT: If categorical encoding was completed and at least some feature engineering was done, ACCEPT.
Do not reject just because columns were "already encoded" - that means the work was done!

Respond with JSON only: {{"decision": "accept" or "retry", "reason": "brief explanation"}}
"""
        eval_response = llm.invoke([HumanMessage(content=evaluation_prompt)])
        decision = _extract_json(eval_response.content)
        
        if not decision:
            decision = {"decision": "accept", "reason": "Could not parse evaluation, accepting current result"}
        
        print(f"\n{'accept' if decision['decision'] == 'accept' else 'decline'} Evaluation: {decision['reason']}")
        
        if decision["decision"] == "accept":
            print(f"\nFeature engineering accepted after {attempt + 1} attempt(s)!")
            break
        
        if attempt < max_attempts - 1:
            print(f"\n Retrying feature engineering...")
            # Don't clear action_log - keep history of what was done
        else:
            print(f"\n Max attempts reached. Using best available result.")
    
    summary_json = best_summary

    engineered_path = "HW3/engineered_data.csv"
    tools.df.to_csv(engineered_path, index=False)

    with open("HW3/engineering_report.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    _write_messages_log(messages, "HW3/agent2_log.txt")
    print(f"\n[Agent 2 Summary] {summary_json.get('summary', '')}")

    return {
        "messages": messages,
        "dataframe": tools.df,
        "engineered_data_path": engineered_path,
        "engineering_summary": summary_json.get("summary", ""),
        "current_agent": "model_trainer",
    }


def execute_python_code(code_string: str, df: pd.DataFrame) -> Dict[str, Any]:
    old_stdout = sys.stdout
    sys.stdout = captured_output = io.StringIO()
    try:
        local_vars = {"df": df, "pd": pd, "np": np}
        exec(code_string, local_vars)
        output = captured_output.getvalue()
        sys.stdout = old_stdout
        return {"output": output, "success": True}
    except Exception as e:
        sys.stdout = old_stdout
        return {"error": str(e), "success": False}


def _extract_metrics(output: str) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    for line in output.splitlines():
        lower = line.lower()
        for key in ["accuracy", "recall", "f1", "precision", "mse", "rmse", "r2"]:
            if key in lower:
                try:
                    if ":" in line:
                        value_str = line.split(":")[-1].strip()
                    elif "=" in line:
                        value_str = line.split("=")[-1].strip()
                    else:
                        continue
                    value = float(value_str)
                    metrics[key] = value
                except ValueError:
                    continue
    return metrics


def _should_accept_metrics(metrics: Dict[str, float]) -> Dict[str, str]:
    """Let the LLM decide if model metrics are acceptable"""
    decision_prompt = f"""
You are an expert ML evaluator deciding whether model metrics are good enough to accept or need improvement.

Current Metrics: {metrics}

Consider:
- For classification: accuracy, precision, recall, F1 score
- For regression: R² score, MSE, RMSE
- Balance between performance and potential overfitting (e.g., R²=1.0 might be suspicious)

Respond with JSON only: {{"decision": "accept" or "retry", "reason": "brief explanation"}}
"""
    response = llm.invoke([HumanMessage(content=decision_prompt)])
    decision_json = _extract_json(response.content)
    
    if not decision_json:
        return {"decision": "retry", "reason": "Could not parse decision response"}
    
    if decision_json.get("decision") not in {"accept", "retry"}:
        decision_json["decision"] = "retry"
    
    return {
        "decision": decision_json.get("decision", "retry"),
        "reason": decision_json.get("reason", "")
    }


def model_trainer_agent(state: AgentState) -> AgentState:
    """Node 3: Model Training Agent"""
    print("\n" + "="*70)
    print(" NODE 3: MODEL TRAINING AGENT")
    print("="*70 + "\n")
    
    df_working = pd.read_csv(state["engineered_data_path"])
    target_col = state["target_column"]
    try:
        with open("engineering_report.json", "r", encoding="utf-8") as f:
            engineering_report = json.load(f)
    except Exception:
        engineering_report = {}

    agent_prompt = f"""You are The Coder, an ML expert specializing in XGBoost.

CONTEXT (Structured Report):
{json.dumps(engineering_report, indent=2)}

Your goal: Generate Python code to train a robust XGBoost model.

Dataset info:
- Shape: {df_working.shape}
- Target: {target_col}
- Features: {[col for col in df_working.columns if col != target_col]}

Generate complete Python code that:
1. Splits data into train/test
2. Trains an XGBoost classifier/regressor
3. Prints metrics (Accuracy, Recall, F1 for classification OR MSE, R2 for regression)
4. Uses reasonable hyperparameters

IMPORTANT:
- The dataframe is already loaded as 'df'
- Print metrics clearly like "Accuracy: 0.85"
- Make sure to import necessary libraries in the code
- Infer classification vs regression based on the target column values
- 
Generate ONLY the Python code, no explanations.
"""

    messages: List[Any] = [HumanMessage(content=agent_prompt)]
    best_metrics: Dict[str, float] = {}
    best_code = ""
    max_attempts = 3

    for attempt in range(max_attempts):
        print(f"\n{'─'*70}")
        print(f"Training Attempt {attempt + 1}/{max_attempts}")
        print(f"{'─'*70}\n")
        
        response = llm.invoke(messages)
        messages.append(response)

        if getattr(response, "content", ""):
            print(f"\n[Agent 3 Reasoning] {response.content[:200]}..." if len(response.content) > 200 else f"\n[Agent 3 Reasoning] {response.content}")

        code = response.content.strip()
        if "```" in code:
            parts = re.split(r"```(?:python)?", code)
            if len(parts) >= 2:
                code = parts[1].split("```")[0].strip()

        print("\n[Agent 3 Generated Code]")
        print("─"*40)
        print(code[:500] + "..." if len(code) > 500 else code)
        print("─"*40 + "\n")

        result = execute_python_code(code, df_working)
        if not result["success"]:
            error_msg = result["error"]
            print(f"\n Execution Failed: {error_msg}\n")
            if attempt < max_attempts - 1:
                messages.append(
                    HumanMessage(
                        content=f"""
The code failed with error: {error_msg}
Fix the code and try again. Generate only Python code.
"""
                    )
                )
                continue
            else:
                print("Max attempts reached. Using last attempted code.")
                best_code = code
                break

        output = result["output"]
        print("\n Execution Successful!")
        print(f"[Output]\n{output}\n")
        
        metrics = _extract_metrics(output)
        best_metrics = metrics
        best_code = code

        if not metrics:
            print("No metrics detected in output\n")
            if attempt < max_attempts - 1:
                messages.append(
                    HumanMessage(
                        content="""
No metrics were detected in the output. Print metrics clearly like:
Accuracy: 0.85
Recall: 0.82
F1: 0.83

Try again with explicit metric printing.
"""
                    )
                )
                continue
            else:
                print(" Max attempts reached. Proceeding without metrics.")
                break

        print(f" Extracted Metrics: {metrics}")
        
        decision = _should_accept_metrics(metrics)
        print(f" Decision: {decision['decision'].upper()} - {decision['reason']}\n")
        
        if decision["decision"] == "accept":
            print(" Metrics accepted! Training complete.\n")
            break
        
        # Only continue if we haven't reached max attempts
        if attempt < max_attempts - 1:
            print("Requesting improved model...\n")
            messages.append(
                HumanMessage(
                    content=f"""
Current metrics: {metrics}
Reason for retry: {decision.get('reason', 'Metrics not satisfactory')}

Generate NEW code with:
- Different hyperparameters (learning_rate, max_depth, n_estimators, subsample)
- Try different preprocessing approaches
- Consider regularization parameters

Generate ONLY the improved Python code.
"""
                )
            )
        else:
            print("  Max attempts reached. Using best model so far.\n")

    _write_messages_log(messages, "agent3_log.txt")

    return {
        "model_metrics": best_metrics,
        "model_code": best_code,
    }


def build_workflow():
    """Build the LangGraph workflow with 3 agent nodes"""
    workflow = StateGraph(AgentState)
    
    # Add three agent nodes
    workflow.add_node("data_cleaner", data_cleaner_agent)
    workflow.add_node("feature_engineer", feature_engineer_agent)
    workflow.add_node("model_trainer", model_trainer_agent)
    
    # Define the sequential flow
    workflow.set_entry_point("data_cleaner")
    workflow.add_edge("data_cleaner", "feature_engineer")
    workflow.add_edge("feature_engineer", "model_trainer")
    workflow.add_edge("model_trainer", END)
    
    return workflow.compile()


def run_automl_pipeline(csv_path: str, target_column: str) -> AgentState:
    """Run the complete AutoML pipeline using LangGraph"""
    print("\n" + "="*70)
    print(" MULTI-AGENT AUTOML PIPELINE WITH LANGGRAPH")
    print("="*70)
    print(f" Dataset: {csv_path}")
    print(f" Target: {target_column}")
    print("="*70 + "\n")
    
    df = pd.read_csv(csv_path)

def build_workflow():
    """Build the LangGraph workflow with 3 agent nodes"""
    workflow = StateGraph(AgentState)
    
    # Add three agent nodes
    workflow.add_node("data_cleaner", data_cleaner_agent)
    workflow.add_node("feature_engineer", feature_engineer_agent)
    workflow.add_node("model_trainer", model_trainer_agent)
    
    # Define the sequential flow
    workflow.set_entry_point("data_cleaner")
    workflow.add_edge("data_cleaner", "feature_engineer")
    workflow.add_edge("feature_engineer", "model_trainer")
    workflow.add_edge("model_trainer", END)
    
    return workflow.compile()


def run_automl_pipeline(csv_path: str, target_column: str) -> AgentState:
    """Run the complete AutoML pipeline using LangGraph"""
    print("\n" + "="*70)
    print(" MULTI-AGENT AUTOML PIPELINE WITH LANGGRAPH")
    print("="*70)
    print(f" Dataset: {csv_path}")
    print(f" Target: {target_column}")
    print("="*70 + "\n")
    
    df = pd.read_csv(csv_path)

    initial_state: AgentState = {
        "messages": [],
        "dataframe": df,
        "target_column": target_column,
        "cleaned_data_path": "",
        "engineered_data_path": "",
        "cleaning_summary": "",
        "engineering_summary": "",
        "model_metrics": {},
        "model_code": "",
        "current_agent": "data_cleaner",
    }

    # Build and execute LangGraph workflow
    app = build_workflow()
    state = app.invoke(initial_state)
    png_bytes = app.get_graph().draw_mermaid_png()
    Path("HW3/langgraph.png").write_bytes(png_bytes)
    logs_line = "- Logs: agent1_log.txt, agent2_log.txt, agent3_log.txt\n" if _should_save_logs() else ""
    report = f"""# Multi-Agent AutoML Pipeline Report

## Dataset
- Path: {csv_path}
- Target: {target_column}
- Final shape: {state['dataframe'].shape}

## Agent 1 - Data Cleaning Summary
{state['cleaning_summary']}

## Agent 2 - Feature Engineering Summary
{state['engineering_summary']}

## Agent 3 - Model Training Results
Final Metrics: {state['model_metrics']}

## Output Files
- Cleaned Data: {state['cleaned_data_path']}
- Engineered Data: {state['engineered_data_path']}
- Reports: cleaning_report.json, engineering_report.json
{logs_line}"""

    with open("HW3/final_report.md", "w", encoding="utf-8") as f:
        f.write(report)

    return state


DEFAULT_CSV_PATH = str(Path(__file__).resolve().parent / "data" / "Wage.csv")
DEFAULT_TARGET_COLUMN = "wage"


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        run_automl_pipeline(sys.argv[1], sys.argv[2])
    else:
        run_automl_pipeline(r"HW3\data\Wage.csv", "wage")
