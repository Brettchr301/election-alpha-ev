import json
from collections import defaultdict, Counter

reg = json.load(open('STRATEGY_REGISTRY.json'))
ap  = json.load(open('ACQUISITION_PLAN.json'))

onhand = {'features_horizon','features_v2','le_theta_matrix','market_outcomes','oc_primary',
          'polymarket_onchain_fills','resolved_markets_expanded','resolved_panel_daily','xvenue_panel'}

src = defaultdict(lambda: {'gran':Counter(),'ids':set(),'fields':Counter(),'minN':Counter()})
for s in reg:
    for ds in s['data_sources']:
        nm = ds['name']
        src[nm]['gran'][ds.get('granularity','')] += 1
        src[nm]['ids'].add(s['id'])
        for f in ds.get('fields',[]):
            src[nm]['fields'][f] += 1
        src[nm]['minN'][ds.get('min_independent_N','')] += 1

META = {
 'resolved_panel_daily':       ('ON-HAND: data/resolved_markets_v2.parquet & historical/resolved_markets_expanded.parquet','easy','daily','~120-409 resolved races, >=3 cycles, down-ballot+primaries','on_hand'),
 'polymarket_onchain_fills':   ('ON-HAND: historical/onchain/oc_primary.parquet & oc_series.parquet (trade/fill-level)','easy','trade','~40+ resolved PM markets at fill level (block_ts/price/size/side/fee/outcome)','on_hand'),
 'features_v2':                ('ON-HAND: data/features_v2.parquet (drift_7d/30d, consensus_spread)','easy','daily','horizon features over the daily panel','on_hand'),
 'xvenue_panel':               ('ON-HAND: data/xvenue_panel.parquet (paired cross-venue snapshots)','easy','daily/intraday','~19 paired cross-venue snapshot markets','on_hand'),
 'le_theta_matrix':            ('ON-HAND: data/calibration_theta.json (Le-2026 216-cell theta) [ACQ rank 6]','easy','static','theta matrix, static (per venue x category x horizon)','on_hand'),
 'market_outcomes':            ('ON-HAND: outcome labels in resolved panels','easy','outcome-only','outcome-only labels for all resolved markets','on_hand'),
 'features_horizon':           ('ON-HAND: features_v2 horizon slices','easy','daily/static','horizon-keyed features','on_hand'),
 'resolved_markets_expanded':  ('ON-HAND: historical/resolved_markets_expanded.parquet','easy','daily','multi-cycle/down-ballot/primary expanded panel','on_hand'),
 'oc_primary':                 ('ON-HAND: historical/onchain/oc_primary.parquet','easy','trade','fill-level primary corpus','on_hand'),
 'kalshi_candles':             ('Kalshi public no-auth /historical/trades + /candlesticks 1-min (ACQ rank 5); acquire_kalshi_candles_batch.py already scaffolded','easy','intraday+daily','~30-60 matched 2022/2024 races at 1-min candle/trade level; up to ~5k Kalshi markets outcome-only','to_acquire'),
 'fundamentals':               ('FRED/BEA + Cook PVI (Wikipedia mirror) + 538 archive + MIT Election Lab returns (ACQ rank 10); collector_d_fundamentals.py scaffolded','moderate','static+daily','per-race static features for ~120-250 races + down-ballot returns','to_acquire'),
 'dune_wallets':               ('Free DUNE_API_KEY -> polymarket_polygon.market_trades / ctfexchange_evt_orderfilled (ACQ rank 2); oc_dune.py returns 401 only for missing key','easy','trade','~120-180 races trade-level WITH wallet identity, 2020-2024 corpus','to_acquire'),
 'google_trends':              ('Google Trends (pytrends, free, rate-limited) (RESEARCH); ~25-120 races / 80 candidates daily search interest','moderate','daily','~25-120 races / 80 candidates, daily search-interest series','to_acquire'),
 'manifold_bets':              ('Manifold full Firebase dump + REST, free no-key (ACQ rank 8); collector_manifold.py + manifold_ondisk_ids.json ready. PLAY-MONEY dynamics lab only','easy','trade/bet-level','~5k-10k resolved binaries, every bet timestamped (dynamics characterization only)','to_acquire'),
 'debate_calendar':            ('Manual curated debate/event calendar (subset of ACQ rank 7)','moderate','static','UTC-timestamped debate dates across cycles','to_acquire'),
 'polymarket_reward_emissions':('Polymarket CLOB getSamplingMarkets reward-config FORWARD CAPTURE (ACQ rank 3); persistent cron collector needed NOW','easy','daily','~40-50 markets reward-config time series (forward poll)','to_acquire'),
 'social_firehose':            ('Twitter/X or Bluesky firehose (paid/limited); high friction','hard','intraday','~6 strategies; intraday social volume/sentiment','to_acquire'),
 'polymarket_orderbook_l2':    ('Polymarket CLOB WebSocket market channel L2 book FORWARD CAPTURE (ACQ rank 4); forward-only daemon','moderate','intraday','~40 markets tick-level L2 book depth/spread (forward-only)','to_acquire'),
 'gdelt_news':                 ('GDELT 2.0 free API/BigQuery; news tone+volume daily/intraday','moderate','daily+intraday','news tone/volume per race-keyword, daily-intraday','to_acquire'),
 'calibration_theta':          ('Re-estimate theta per cycle from on-hand panel (derived) OR Le matrix (ACQ rank 6)','easy','static','derived per-cell calibration, static','to_acquire'),
 'vote_count_feed':            ('Election-night vote-count feed (AP/DDHQ or scrape); near-blocked for backtest (ACQ rank 12 family)','hard','intraday','sub-minute returns feed, election-night only','to_acquire'),
 'race_call_timestamps':       ('AP/Decision Desk HQ call timestamps (ACQ rank 12) - commercial, election-night, UN-backtestable','blocked','intraday','sub-minute call triggers; operational not statistical','to_acquire'),
 'polymarket_orderbook_events':('Polymarket CLOB WS order-book events FORWARD CAPTURE (ACQ rank 4 family)','moderate','intraday','event-by-event book updates (forward-only)','to_acquire'),
 'wikipedia_pageviews':        ('Wikimedia Pageviews REST API, free','easy','daily','daily pageviews per candidate/topic','to_acquire'),
 'polls_release_log':          ('538 pollster archive + curated release log (subset ACQ rank 10)','moderate','daily+intraday','timestamped poll releases','to_acquire'),
 'forecast_model_probs':       ('538 / Economist model archive scrape','moderate','daily','model-implied probabilities daily','to_acquire'),
 'political_event_calendar':   ('Curated structural-vs-interpretive event calendar (ACQ rank 7)','moderate','static','UTC event taxonomy (debates/indictments/dropouts/rulings)','to_acquire'),
 'predictit_panel':            ('PredictIt panel - already on disk (predictit_all.json) needs normalize','easy','daily','PredictIt daily price panel (on disk, unnormalized)','to_acquire'),
 'dropout_calendar':           ('Manual dropout calendar (subset ACQ rank 7)','moderate','static','candidate dropout dates','to_acquire'),
 'polymarket_trades_with_wallet':('Polymarket /trades API + wallet join OR Dune (ACQ rank 1+2)','easy','trade','~40 markets trade-level with wallet','to_acquire'),
 'event_calendar':             ('Curated event calendar (ACQ rank 7 family)','moderate','static','generic event timestamps','to_acquire'),
 'fomc_calendar':              ('Public FOMC schedule (free, static)','easy','static','FOMC meeting dates','to_acquire'),
 'macro_release_calendar':     ('BLS/BEA release calendars (free, static)','easy','static','macro release dates','to_acquire'),
 'ballot_milestone_calendar':  ('Manual ballot-deadline calendar','easy','static','filing/ballot milestone dates','to_acquire'),
 'precinct_reporting_bias_prior':('MEDSL precinct reporting-order priors (derived)','moderate','static','precinct count-order bias prior','to_acquire'),
 'holiday_recess_calendar':    ('Public congressional recess calendar (free)','easy','static','recess/holiday dates','to_acquire'),
 'poll_release_calendar':      ('Poll release calendar (subset 538)','moderate','static','poll release schedule','to_acquire'),
 'betfair_tick':               ('Betfair Historic ADVANCED/PRO PAID (ACQ rank 11); confirm politics BEFORE buying; US-person friction','hard','intraday','dozens of intl real-money cycles, 1s/50ms tick','to_acquire'),
 'metaculus_predictions':      ('Metaculus public API (free)','easy','daily','community forecast series','to_acquire'),
 'sportsbook_closing_lines':   ('Sportsbook odds archive (scrape/paid)','moderate','outcome-only','closing-line outcomes for transfer test','to_acquire'),
 'uma_oracle_events':          ('UMA OptimisticOracleV2 + DVM subgraph, free The Graph (ACQ rank 9)','moderate','trade','dozens of disputes/proposals (small N)','to_acquire'),
 'legal_event_calendar':       ('Manual legal/court-ruling calendar (subset ACQ rank 7)','moderate','static','court ruling/indictment dates','to_acquire'),
 'endorsement_calendar':       ('Manual endorsement calendar','moderate','static','major endorsement dates','to_acquire'),
 'election_event_calendar':    ('Curated election event calendar','moderate','static','election milestone dates','to_acquire'),
 'polymarket_l3_book':         ('Polymarket L3 full order book FORWARD CAPTURE (WS, rank 4 family)','moderate','trade','per-order book (forward-only)','to_acquire'),
 'polymarket_trades_api':      ('Polymarket Data API /trades public no-auth, ~1000/hr (ACQ rank 1)','easy','trade','~40-50 markets per-fill, second-resolution','to_acquire'),
 'wikipedia_revisions':        ('Wikimedia revisions API, free','easy','daily','article edit activity','to_acquire'),
 'weather_forecast':           ('NWS/Open-Meteo free API','easy','daily','election-day weather by region','to_acquire'),
 'early_vote_reports':         ('Early/mail vote report scrape (US Elections Project)','moderate','daily','early-vote counts by state','to_acquire'),
}

def srcs_of(s):
    return set(ds['name'] for ds in s['data_sources'])

acquired = set(onhand)
remaining = [s for s in reg if srcs_of(s) - acquired]
order = []
while remaining:
    gain = defaultdict(list)
    for s in remaining:
        miss = srcs_of(s) - acquired
        if len(miss) == 1:
            gain[next(iter(miss))].append(s['id'])
    if not gain:
        appear = defaultdict(int)
        for s in remaining:
            for nm in srcs_of(s) - acquired:
                appear[nm] += 1
        best = max(appear, key=lambda k: appear[k])
        order.append((best, 0)); acquired.add(best); continue
    best = max(gain, key=lambda k: len(gain[k]))
    order.append((best, len(gain[best]))); acquired.add(best)
    remaining = [s for s in remaining if srcs_of(s) - acquired]
order_idx = {nm: i for i, (nm, _) in enumerate(order)}
order_d = dict(order)

def n_unlocked_if_only(nm):
    return sum(1 for s in reg if (srcs_of(s) - onhand) == {nm})

rollup = []
for nm in sorted(src, key=lambda x: -len(src[x]['ids'])):
    method, feas, gran, vol, status = META.get(nm, ('UNKNOWN','moderate','','',''))
    rollup.append({
        'source': nm,
        'on_hand': nm in onhand,
        'granularity': gran or '/'.join(sorted(src[nm]['gran'])),
        'appears_in_n_strategies': len(src[nm]['ids']),
        'n_strategies_solely_blocked_by_this': n_unlocked_if_only(nm),
        'greedy_unlock_when_acquired': (None if nm in onhand else order_d.get(nm, 0)),
        'greedy_rank': (None if nm in onhand else order_idx.get(nm)),
        'volume_needed': vol,
        'top_fields': [f for f, _ in src[nm]['fields'].most_common(8)],
        'representative_min_independent_N': src[nm]['minN'].most_common(1)[0][0],
        'acquisition_method': method,
        'feasibility': feas,
    })

onhand_batch = [s['id'] for s in reg if all(ds.get('on_hand') is True for ds in s['data_sources'])]
cb = Counter(s['class'] for s in reg if s['id'] in onhand_batch)

acq_order = []
cum = len(onhand_batch)
for nm, n in order:
    cum += n
    m = META.get(nm, ('','','','',''))
    acq_order.append({'source': nm, 'unlocks': n, 'cumulative_testable': cum,
                      'feasibility': m[1], 'acquisition_method': m[0], 'volume_needed': m[3]})

plan = {
 'headline': ('575 strategies across 49 distinct data sources. ' + str(len(onhand_batch)) +
              ' testable NOW with zero acquisition (9 on-hand sources). Greedy acquisition of the top 3 '
              '(kalshi_candles, fundamentals, dune_wallets) lifts coverage to 486/575 (85%); all 575 reachable '
              'via 40 sources but the long tail is 1-strategy curated calendars.'),
 'n_strategies': len(reg),
 'n_distinct_sources': len(src),
 'on_hand_sources': sorted(onhand),
 'immediate_on_hand_batch': {
    'count': len(onhand_batch),
    'by_class': dict(cb.most_common()),
    'note': 'Strategies whose EVERY data_source is on_hand=true. Test these first on the dartboard harness with zero acquisition.',
    'strategy_ids': onhand_batch,
 },
 'source_rollup': rollup,
 'acquisition_order_greedy': acq_order,
 'acquisition_order_summary': [o['source'] for o in acq_order],
 'notes': [
   'Greedy = at each step pick the single source that fully unlocks the most still-blocked strategies (a strategy unlocks only when ALL its sources are available).',
   'Top-3 (kalshi_candles +34, fundamentals +32, dune_wallets +20) = +86 strategies, all easy/moderate and already scaffolded (acquire_kalshi_candles_batch.py, collector_d_fundamentals.py, oc_dune.py just needs a free key).',
   'PROVEN-NULL guard: naive daily-close beat-the-line, static cross-venue arb, and logical Dutch-book arb already failed the EV proof. Many fundamentals/stat-arb variants here are that same idea re-skinned; prioritize the on-hand microstructure/smart-money/settlement batch over re-running the factor cluster.',
   'manifold_bets and google_trends are dynamics / leading-indicator labs (play-money, search). Use for shape/half-life estimation, not direct PnL claims.',
   'race_call_timestamps / vote_count_feed / betfair_tick are hard or blocked: forward-only, paid, or UN-backtestable. Defer.',
   'Long tail (greedy rank 18+) is mostly 1-strategy curated calendars. Cheap to hand-build but low unlock-per-effort; batch them only after the top sources are tested.',
 ],
}
json.dump(plan, open('DATA_PLAN.json','w'), indent=2)
print('WROTE DATA_PLAN.json')
print('on_hand batch:', len(onhand_batch), '/', len(reg))
print('distinct sources:', len(src))
print('top acq:', [(o['source'], o['unlocks'], o['cumulative_testable']) for o in acq_order[:6]])
