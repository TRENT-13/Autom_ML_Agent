# Multi-Agent AutoML Pipeline Using LangGraph

## Overview

This project implements an autonomous machine learning pipeline powered by large language models (LLMs) and orchestrated through LangGraph. The system employs three specialized AI agents that collaboratively perform data cleaning, feature engineering, and model training tasks with minimal human intervention. The pipeline demonstrates the application of agentic AI systems for end-to-end automated machine learning workflows.

## Project Motivation

Traditional AutoML systems rely on predefined heuristics and rule-based decision trees. This project explores a novel paradigm where LLM-powered agents make contextual, reasoning-based decisions about data preprocessing and model selection. By leveraging the reasoning capabilities of large language models, the system can adapt to different datasets and make human-like judgments about data quality issues, feature engineering strategies, and model optimization approaches.

## Architecture

### Multi-Agent System Design

The pipeline consists of three sequential agents, each with specialized responsibilities:

1. **Agent 1: The Auditor (Data Cleaning Agent)**
   - Inspects dataset metadata and identifies data quality issues
   - Analyzes missing values, data types, and statistical properties
   - Makes autonomous decisions about imputation strategies or column removal
   - Implements iterative refinement with self-evaluation mechanisms

2. **Agent 2: The Architect (Feature Engineering Agent)**
   - Performs categorical variable encoding (one-hot and label encoding)
   - Creates interaction features through mathematical expressions
   - Conducts correlation analysis to identify predictive features
   - Selects optimal feature subsets to reduce dimensionality

3. **Agent 3: The Coder (Model Training Agent)**
   - Generates executable Python code for XGBoost model training
   - Implements train-test splitting and hyperparameter configuration
   - Evaluates model performance using appropriate metrics
   - Iteratively refines hyperparameters based on performance feedback

### Orchestration Framework

The system uses **LangGraph**, a framework for building stateful multi-agent applications with LLMs. LangGraph provides:

- **State Management**: Maintains shared state across agents including dataframes, metadata, and intermediate results
- **Sequential Execution**: Ensures proper data flow between agents
- **Tool Binding**: Connects LLM reasoning with executable Python functions
- **Message History**: Preserves context and decision history throughout the pipeline

## Technical Implementation

### State Machine

The pipeline state is defined using TypedDict with the following components:

```python
class AgentState(TypedDict):
    messages: List[Any]                    # Conversation history
    dataframe: pd.DataFrame                # Working dataset
    target_column: str                     # Target variable name
    cleaned_data_path: str                 # Path to cleaned data
    engineered_data_path: str              # Path to engineered features
    cleaning_summary: str                  # Cleaning report
    engineering_summary: str               # Engineering report
    model_metrics: Dict[str, float]        # Model performance metrics
    model_code: str                        # Generated training code
    current_agent: str                     # Active agent identifier
```

### Tool System

Each agent has access to domain-specific tools implemented through the `DataCleaningTools` class:

**Data Cleaning Tools:**
- `inspect_metadata()`: Returns dataset shape, dtypes, and null counts
- `get_column_stats(col)`: Provides detailed statistics for individual columns
- `impute_missing(col, strategy)`: Fills missing values using mean, median, or mode
- `drop_column(col)`: Removes columns from the dataset

**Feature Engineering Tools:**
- `create_interaction(new_col, expression)`: Creates derived features using mathematical expressions
- `encode_categorical(col, method)`: Converts categorical variables to numeric representations
- `correlation_analysis(target)`: Computes feature-target correlations
- `select_top_features(target, k)`: Retains top k most predictive features

### Iterative Refinement Mechanism

Each agent implements a three-attempt refinement loop:

1. **Initial Attempt**: Agent analyzes data and takes actions based on initial assessment
2. **Self-Evaluation**: LLM evaluates the quality of completed work using structured criteria
3. **Retry Logic**: If evaluation fails, agent receives feedback and attempts improvement
4. **Convergence**: Process terminates on success or after maximum attempts

This mechanism ensures robustness and quality without manual intervention.

### Code Generation and Execution

Agent 3 generates complete Python code for model training:

- Uses `exec()` with controlled namespace containing pandas, numpy, and the working dataframe
- Captures stdout to extract printed metrics
- Parses metrics using regex patterns to detect accuracy, R², MSE, etc.
- Implements error handling and code refinement on execution failures

### Safety and Isolation

The code execution environment is sandboxed:
- Limited namespace with only necessary libraries
- No file system access beyond designated paths
- Standard output capture prevents unintended side effects
- Exception handling prevents pipeline crashes

## Dataset

The project uses the **Wage dataset** containing 3,000 observations with 12 variables:

- **Target Variable**: `wage` (continuous)
- **Features**: age, sex, marital status, race, education, region, job class, health, health insurance, log wage, year
- **Data Types**: Mix of numeric and categorical variables
- **Data Quality**: Complete dataset with no missing values

## Results

### Pipeline Outputs

1. **clean_data.csv**: Dataset after cleaning operations
2. **engineered_data.csv**: Dataset with encoded features and engineered interactions
3. **cleaning_report.json**: Structured report of cleaning decisions and actions
4. **engineering_report.json**: Documentation of feature transformations
5. **final_report.md**: Consolidated summary of all pipeline stages
6. **langgraph.png**: Visual representation of the state machine workflow

### Performance Metrics

The trained XGBoost model achieves:
- **MSE**: 3.57
- **R²**: 1.0

(Note: R² = 1.0 indicates potential overfitting and would benefit from additional validation techniques)

## Requirements

```
langchain==1.1.3
langchain-core==1.1.3
langchain-openai
langgraph==1.0.4
pandas
numpy
scikit-learn
xgboost
python-dotenv
```

## Configuration

Create a `.env` file with the following variables:

```
API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-4o-mini
SAVE_AGENT_LOGS=1
```

## Usage

### Basic Execution

```python
python automl_pipeline.py
```

This will process the default Wage.csv dataset with target variable `wage`.

### Custom Dataset

```python
python automl_pipeline.py path/to/your/data.csv target_column_name
```

### Programmatic Usage

```python
from automl_pipeline import run_automl_pipeline

state = run_automl_pipeline("data/Wage.csv", "wage")
print(state["model_metrics"])
```

## Key Design Decisions

### Why LangGraph?

LangGraph was chosen over alternative frameworks for several reasons:
- Native support for stateful agent workflows
- Seamless integration with LangChain's tool system
- Built-in message history management
- Visual workflow representation capabilities

### Why Three Agents?

The separation of concerns follows software engineering best practices:
- Each agent has clear, focused responsibilities
- Modular design allows independent testing and improvement
- Sequential flow mirrors typical ML workflow stages

### Why XGBoost?

XGBoost was selected as the modeling framework because:
- Excellent performance on structured/tabular data
- Handles both classification and regression
- Built-in regularization prevents overfitting
- Minimal hyperparameter tuning required for baseline performance

## Limitations and Future Work

### Current Limitations

1. **Limited Model Selection**: Only supports XGBoost, not neural networks or classical models
2. **No Cross-Validation**: Single train-test split may not generalize well
3. **Basic Feature Engineering**: Limited to simple mathematical interactions
4. **Sequential Execution**: Agents cannot collaborate or negotiate
5. **Context Window**: Long message histories may exceed LLM context limits

### Potential Improvements

1. **Ensemble Methods**: Implement voting or stacking across multiple model types
2. **Advanced Feature Engineering**: Add polynomial features, automated binning, time-series transformations
3. **Hyperparameter Optimization**: Integrate Optuna or Ray Tune for systematic search
4. **Cross-Validation**: Implement k-fold validation with stratification
5. **Collaborative Agents**: Allow agents to communicate and revise previous decisions
6. **Explanation Generation**: Add interpretability tools (SHAP, LIME) for model insights
7. **Streaming Execution**: Process large datasets in batches to handle memory constraints

## Technical Challenges Solved

1. **DataFrame Serialization**: LangGraph requires JSON-serializable state, necessitating separate handling of DataFrames through file paths
2. **Tool Context Management**: Implemented wrapper class to provide DataFrame context to tool functions
3. **Metric Extraction**: Developed regex-based parser to extract metrics from unstructured text output
4. **Code Safety**: Controlled execution environment prevents arbitrary code execution risks
5. **Agent Communication**: Structured JSON reports enable clear information transfer between agents

## Conclusion

This project demonstrates the viability of LLM-powered autonomous machine learning pipelines. By combining reasoning capabilities of large language models with structured tool systems and state management, we achieve a flexible AutoML system that can adapt to diverse datasets without hard-coded rules. The multi-agent architecture provides modularity and interpretability, making it easier to understand and improve individual components.

The success of this approach suggests promising directions for future research in automated machine learning, particularly in scenarios requiring contextual understanding and adaptive decision-making beyond traditional heuristic-based systems.

## License

This project is developed for academic purposes as part of Applied LLM Systems coursework.

## References

- LangChain Documentation: https://python.langchain.com/
- LangGraph Documentation: https://langchain-ai.github.io/langgraph/
- XGBoost Documentation: https://xgboost.readthedocs.io/
