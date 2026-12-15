"""Web interface for Pham Kim Long's experimental portfolio prototype."""
import streamlit as st
from runner import run_analysis
st.set_page_config(page_title='Forecasting Prototypes | Pham Kim Long',page_icon='📊',layout='wide')
st.title('Forecasting Prototypes')
st.caption('Independent project · Pham Kim Long')
st.warning('Experimental project. Not backtested. Not investment advice. Outputs may be incorrect; a working interface does not establish forecasting accuracy.')
mode=st.selectbox('Analysis mode',['Execution planner','Investment analysis','Experimental calibration'])
if mode=='Experimental calibration':
    st.info('Runs an exploratory historical-validation routine contained in the supplied engine. No reliable backtest or predictive track record is claimed. This mode can take longer.')
with st.form('analysis'):
    exchange=st.selectbox(
    'Exchange',
    ['mexc', 'binance', 'bybit'],
    help='MEXC currently works on this deployment. Binance and Bybit may reject requests from the hosting server.'
)
    symbols=st.multiselect('Symbols (maximum three)',['BTCUSDT','ETHUSDT','BNBUSDT','SOLUSDT','XRPUSDT','ADAUSDT','AVAXUSDT','DOTUSDT','DOGEUSDT'],default=['BTCUSDT'],max_selections=3)
    base_tf,confirm_tf='1h','4h';balance,leverage=10000.,1.;horizon=45
    if mode=='Execution planner':
        preset=st.selectbox('Base / confirmation timeframe',['15m / 1h','1h / 4h','4h / 1d'],index=1)
        base_tf,confirm_tf=preset.split(' / ')
        balance=st.number_input('Hypothetical balance (USDT)',min_value=1.,max_value=10000000.,value=10000.,step=100.)
        leverage=st.number_input('Hypothetical leverage',min_value=1.,max_value=100.,value=1.,step=1.)
    if mode=='Experimental calibration':
        horizon=st.number_input('Forecast horizon (days)',min_value=7,max_value=180,value=45,step=1)
    submitted=st.form_submit_button('Run analysis')
if submitted:
    if not symbols:st.error('Select at least one symbol.')
    for symbol in symbols:
        st.subheader(symbol)
        try:
            with st.spinner('Fetching market data and running the experimental engine…'):
                result=run_analysis(mode,exchange,symbol,base_tf,confirm_tf,balance,leverage,horizon)
            st.caption(f"Exchange: {result['exchange']} · Generated: {result['generated_at']} · Last closed candle: {result['last_closed_candle']}")
            st.line_chart(result['chart'])
            st.code(result['text'],language=None)
            st.download_button('Download output',result['text'],file_name=f'{symbol}-experimental-output.txt',mime='text/plain',key=f'download-{symbol}')
        except Exception as exc:
            st.error(f'Analysis unavailable: {type(exc).__name__}: {exc}')
            st.info('The exchange may restrict access from this hosting region or may be temporarily unavailable. Try a different exchange or symbol. No replacement result has been fabricated.')
else:
    st.info('Choose settings and select Run analysis. No market request runs until you submit.')
st.caption('One analysis per click. This app does not submit orders or require exchange account credentials.')
