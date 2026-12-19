"""RT-IoT2022 frozen Step 6 model performance benchmark.
Does NOT retrain the Random Forest/calibrator or modify frozen thresholds.
Requirements: pip install pandas numpy scikit-learn joblib psutil
"""
import json, os, threading, time, warnings
from datetime import datetime, timezone
from pathlib import Path
import joblib, numpy as np, pandas as pd, psutil
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
warnings.filterwarnings('ignore', category=UserWarning)

# Edit only if your project folder differs.
PROJECT_DIR = Path(r"C:\Users\pc\Desktop\Secure_IoT_Project")
DATASET_PATH = PROJECT_DIR / 'RT_IOT2022.csv'
STEP6_DIR = PROJECT_DIR / 'Step6_RT_Risk_Assessment_Results'
MODEL_PATH = STEP6_DIR / 'RT_Final_Calibrated_RF.pkl'
EXISTING_TEST_OUTPUT = STEP6_DIR / 'RT_Independent_Test_Risk_Output.csv'
OUTPUT_DIR = STEP6_DIR / 'system_performance_benchmark'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE, EXPECTED_TEST_RECORDS, BATCH_SIZE, SAMPLE_INTERVAL = 42, 23585, 100000, 0.1
NORMAL_CLASSES = {'Thing_Speak', 'MQTT_Publish', 'Wipro_bulb'}
EXPECTED_TOP10 = [
    'fwd_pkts_payload.avg', 'fwd_pkts_payload.max', 'fwd_subflow_bytes',
    'flow_pkts_payload.tot', 'flow_pkts_payload.std', 'fwd_pkts_payload.tot',
    'bwd_subflow_bytes', 'flow_iat.min', 'flow_pkts_payload.max', 'flow_pkts_payload.avg'
]

def make_encoder():
    try: return OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError: return OneHotEncoder(handle_unknown='ignore', sparse=False)

def norm_name(name):
    name = str(name)
    return name.split('__', 1)[1] if '__' in name else name

def prepare_test():
    print('Loading original RT-IoT2022 dataset...')
    df = pd.read_csv(DATASET_PATH)
    if 'Attack_type' not in df: raise KeyError("Expected 'Attack_type' column is missing.")
    if 'Unnamed: 0' in df: df = df.drop(columns=['Unnamed: 0'])
    df = df.drop_duplicates(keep='first').reset_index(drop=True)
    if 'bwd_URG_flag_count' in df: df = df.drop(columns=['bwd_URG_flag_count'])
    if 'service' in df: df['service'] = df['service'].replace('-', 'unknown').fillna('unknown')
    missing = int(df.isna().sum().sum())
    numeric = df.select_dtypes(include=[np.number]).columns
    infinite = int(np.isinf(df[numeric]).sum().sum())
    if missing or infinite: raise ValueError(f'Preprocessing check failed: missing={missing}, infinite={infinite}.')
    y = np.where(df['Attack_type'].isin(NORMAL_CLASSES), 0, 1).astype(int)
    X = df.drop(columns=['Attack_type'])
    X_train, X_test, y_train, y_test = train_test_split(
        X, pd.Series(y, index=X.index), test_size=.20, stratify=y, random_state=RANDOM_STATE
    )
    cats = [c for c in ['proto', 'service'] if c in X_train.columns]
    nums = [c for c in X_train.columns if c not in cats]
    encoder = ColumnTransformer([
        ('categorical', make_encoder(), cats), ('numeric', 'passthrough', nums)
    ], remainder='drop')
    # Refit preprocessing only on training data; the saved ML model is NOT fitted.
    encoder.fit(X_train)
    X_test_encoded = pd.DataFrame(encoder.transform(X_test), columns=encoder.get_feature_names_out(), index=X_test.index)
    by_normalized_name = {}
    for col in X_test_encoded.columns: by_normalized_name.setdefault(norm_name(col), col)
    missing_features = [x for x in EXPECTED_TOP10 if x not in by_normalized_name]
    if missing_features: raise KeyError(f'Frozen MI Top-10 features not found: {missing_features}')
    selected = [by_normalized_name[x] for x in EXPECTED_TOP10]
    X_test_top10 = X_test_encoded[selected].copy()
    if len(X_test_top10) != EXPECTED_TEST_RECORDS:
        raise ValueError(f'Expected {EXPECTED_TEST_RECORDS:,} independent test records, reconstructed {len(X_test_top10):,}. Stopping to avoid benchmarking a different test set.')
    return X_test_top10, np.asarray(y_test, dtype=int), selected

class Sampler:
    def __init__(self):
        self.p = psutil.Process(os.getpid()); self.stop_event = threading.Event(); self.cpu=[]; self.ram=[]
    def loop(self):
        self.p.cpu_percent(interval=None)
        while not self.stop_event.wait(SAMPLE_INTERVAL):
            try:
                self.cpu.append(float(self.p.cpu_percent(interval=None)))
                self.ram.append(float(self.p.memory_info().rss / 1024**2))
            except (psutil.NoSuchProcess, psutil.AccessDenied): break
    def start(self): self.thread=threading.Thread(target=self.loop, daemon=True); self.thread.start()
    def stop(self): self.stop_event.set(); self.thread.join(timeout=2)

def attack_probability(model, X):
    p = model.predict_proba(X); classes = list(model.classes_)
    if 1 not in classes: raise ValueError(f'Attack class 1 not found in model classes: {classes}')
    return p[:, classes.index(1)]

def main():
    started = datetime.now(timezone.utc).isoformat()
    for p in (DATASET_PATH, MODEL_PATH):
        if not p.exists(): raise FileNotFoundError(f'Required file not found: {p}\nCheck PROJECT_DIR and Step 6 output files.')
    print('Loading existing frozen calibrated RT-IoT2022 model...')
    t = time.perf_counter(); model = joblib.load(MODEL_PATH); model_load = time.perf_counter()-t
    prep_start = time.perf_counter(); X_test, y_test, selected = prepare_test(); prep_time = time.perf_counter()-prep_start
    process = psutil.Process(os.getpid()); ram_before = process.memory_info().rss/1024**2
    sampler = Sampler(); batch_rows=[]; preds=[]
    print('Measuring prediction time, CPU, and RAM...')
    t = time.perf_counter(); sampler.start()
    try:
        for start in range(0, len(X_test), BATCH_SIZE):
            end=min(start+BATCH_SIZE, len(X_test)); batch=X_test.iloc[start:end]
            bt=time.perf_counter(); p=attack_probability(model,batch); latency=time.perf_counter()-bt
            preds.append(p); batch_rows.append({'batch_number':len(batch_rows)+1,'start_record_index':start,'end_record_index_exclusive':end,'records_in_batch':len(batch),'batch_prediction_latency_seconds':latency,'records_per_second_in_batch':len(batch)/latency if latency else None})
    finally: sampler.stop()
    prediction_time=time.perf_counter()-t; probs=np.concatenate(preds); ram_after=process.memory_info().rss/1024**2
    if len(probs)!=len(y_test): raise RuntimeError('Prediction count differs from test record count.')
    risk_scores=np.clip(probs*100,0,100)
    consistency={'status':'not_available','stored_output_rows':None,'mean_absolute_probability_difference':None,'mean_absolute_risk_score_difference':None}
    if EXISTING_TEST_OUTPUT.exists():
        old=pd.read_csv(EXISTING_TEST_OUTPUT); consistency['stored_output_rows']=len(old)
        if len(old)==len(probs) and 'Calibrated_P_Attack' in old:
            consistency['mean_absolute_probability_difference']=float(np.mean(np.abs(old['Calibrated_P_Attack'].to_numpy(float)-probs)))
            if 'Risk_Score' in old: consistency['mean_absolute_risk_score_difference']=float(np.mean(np.abs(old['Risk_Score'].to_numpy(float)-risk_scores)))
            consistency['status']='matched' if consistency['mean_absolute_probability_difference']<1e-8 else 'different_order_or_values'
        else: consistency['status']='row_count_or_probability_column_mismatch'
    pred05=(probs>=.5).astype(int)
    batch_df=pd.DataFrame(batch_rows); batch_path=OUTPUT_DIR/'rt_iot2022_batch_latency_results.csv'; batch_df.to_csv(batch_path,index=False)
    lat=batch_df['batch_prediction_latency_seconds'].to_numpy()
    summary={
      'benchmark_name':'RT-IoT2022 frozen calibrated Random Forest system-performance benchmark',
      'run_started_utc':started,'model_file':str(MODEL_PATH),'dataset_file':str(DATASET_PATH),
      'existing_independent_test_output':str(EXISTING_TEST_OUTPUT) if EXISTING_TEST_OUTPUT.exists() else None,
      'evaluation_set':'Reconstructed original stratified independent test partition (random_state=42)',
      'model_retrained':False,'calibrator_refitted':False,'risk_thresholds_modified':False,
      'test_records':len(X_test),'number_of_features':X_test.shape[1],'features_in_model_order':selected,
      'batch_size':BATCH_SIZE,'number_of_prediction_batches':len(batch_df),
      'model_load_time_seconds':model_load,'test_data_preparation_time_seconds':prep_time,
      'prediction_time_seconds':prediction_time,'model_load_plus_prediction_seconds':model_load+prediction_time,
      'preparation_plus_model_load_plus_prediction_seconds':prep_time+model_load+prediction_time,
      'throughput_records_per_second':len(X_test)/prediction_time if prediction_time else None,
      'average_inference_time_ms_per_record':prediction_time*1000/len(X_test),
      'batch_latency_seconds_mean':float(np.mean(lat)),'batch_latency_seconds_median':float(np.median(lat)),
      'batch_latency_seconds_p95':float(np.percentile(lat,95)),'batch_latency_seconds_max':float(np.max(lat)),
      'process_ram_mb_before_inference':ram_before,'process_ram_mb_after_inference':ram_after,
      'cpu_utilization_process_percent_mean':float(np.mean(sampler.cpu)) if sampler.cpu else None,
      'cpu_utilization_process_percent_max_sampled':float(np.max(sampler.cpu)) if sampler.cpu else None,
      'process_ram_mb_mean_sampled':float(np.mean(sampler.ram)) if sampler.ram else None,
      'process_ram_mb_peak_sampled':float(np.max(sampler.ram)) if sampler.ram else None,
      'cpu_ram_sampling_interval_seconds':SAMPLE_INTERVAL,'cpu_sample_count':len(sampler.cpu),'ram_sample_count':len(sampler.ram),
      'supplementary_binary_metrics_at_p_attack_0_5':{
        'accuracy':float(accuracy_score(y_test,pred05)),
        'macro_precision':float(precision_score(y_test,pred05,average='macro',zero_division=0)),
        'macro_recall':float(recall_score(y_test,pred05,average='macro',zero_division=0)),
        'macro_f1':float(f1_score(y_test,pred05,average='macro',zero_division=0)),
        'weighted_f1':float(f1_score(y_test,pred05,average='weighted',zero_division=0)),
        'note':'Supplementary binary metrics at P(Attack)>=0.5; not substitutes for the frozen LOW/MEDIUM/HIGH policy metrics.'},
      'saved_step6_prediction_consistency_check':consistency,
      'resource_measurement_note':'CPU and RAM are sampled for this Python process, not whole-machine totals; short peaks may be missed.',
      'comparability_note':'Uses the same configured maximum batch size (100,000) as CICIoT2023. The RT independent test set has 23,585 records, so this run normally has one batch; its latency percentiles are not a meaningful multi-batch distribution. Preprocessing time is separate because RT features are reconstructed from the original CSV.'}
    summary_path=OUTPUT_DIR/'rt_iot2022_system_performance_summary.json'
    summary_path.write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('\n===== RT-IoT2022 SYSTEM-PERFORMANCE BENCHMARK =====')
    for k,v in summary.items(): print(f'{k}: {v}')
    print('\nSaved benchmark files to:'); print(summary_path); print(batch_path)
    print('\nCompleted without retraining/recalibrating the model or changing risk thresholds.')

if __name__=='__main__': main()
