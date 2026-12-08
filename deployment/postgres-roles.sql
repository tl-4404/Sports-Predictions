\set ON_ERROR_STOP on
\getenv web_password SHADOW_WEB_PASSWORD
\getenv scheduler_password SHADOW_SCHEDULER_PASSWORD
CREATE ROLE sportsaid_scheduler LOGIN INHERIT PASSWORD :'scheduler_password';
GRANT trading_bot_role TO sportsaid_scheduler;
CREATE ROLE sportsaid_web LOGIN PASSWORD :'web_password';
GRANT USAGE ON SCHEMA quant_ledger, app_web TO sportsaid_web;
GRANT SELECT ON quant_ledger.clv_audit_report, quant_ledger.shadow_forecasts TO sportsaid_web;
GRANT SELECT, INSERT ON app_web.users, app_web.support_tickets, app_web.saved_picks TO sportsaid_web;
GRANT DELETE ON app_web.saved_picks TO sportsaid_web;
