"""One-shot adapter for the supplied experimental engine. No trade execution."""
from datetime import datetime, timezone
import re
import crypto_engine as engine

def run_analysis(mode, exchange, symbol, base_tf='1h', confirm_tf='4h', balance=10000., leverage=1., horizon=45):
    if exchange not in ('binance','mexc','bybit'):
        raise ValueError('Choose a supported exchange.')
    symbol=engine.normalize_symbol(symbol)
    if not re.fullmatch(r'[A-Z0-9]{3,25}',symbol):
        raise ValueError('Use a symbol such as BTCUSDT.')
    if balance<=0 or not 1<=leverage<=100:
        raise ValueError('Use a positive demo balance and leverage between 1 and 100.')
    if mode=='Execution planner':
        btc=engine.get_btc_trend(exchange)
        dom=engine.btc_dominance_proxy(exchange)
        state=engine.build_market_state(symbol,base_tf,confirm_tf,exchange=exchange,btc_closes=btc.get('closes'))
        cfg=engine.RiskConfig()
        setup=engine.build_setup(state,float(balance),float(leverage),cfg,btc,dom)
        outlook=engine.long_term_outlook(symbol,exchange)
        text=engine.render_single_coin_text(state,setup,balance,leverage,cfg,btc,outlook)
        candles=engine.fetch_klines(symbol,engine.map_interval(exchange,base_tf),limit=120,exchange=exchange)
    elif mode=='Investment analysis':
        report=engine.analyze_investment(symbol,exchange)
        text=engine.render_investment_text(report)
        candles=engine._fetch_daily_extended(symbol,exchange).tail(120)
    elif mode=='Experimental calibration':
        if not 7<=int(horizon)<=180:raise ValueError('Choose a forecast horizon from 7 to 180 days.')
        out=engine.analyze_with_calibration(symbol,exchange,horizon=int(horizon))
        text=engine.render_investment_text(out['report'])+'\n\n'+engine.render_calibration_compare(out)
        candles=engine._fetch_daily_extended(symbol,exchange).tail(120)
    else:
        raise ValueError('Choose a supported mode.')
    text=re.sub(r'\x1b\[[0-9;]*m','',text)
    return {'text':text,'chart':candles.set_index('open_time')[['close']],
            'generated_at':datetime.now(timezone.utc).strftime('%d %B %Y %H:%M UTC'),
            'last_closed_candle':str(candles['open_time'].iloc[-1]),'exchange':exchange,'symbol':symbol}
