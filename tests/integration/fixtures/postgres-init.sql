CREATE SCHEMA IF NOT EXISTS sales;
CREATE SCHEMA IF NOT EXISTS finance;

CREATE TABLE IF NOT EXISTS sales.customers (
    customer_id INTEGER PRIMARY KEY,
    email TEXT NOT NULL,
    region TEXT NOT NULL
);
COMMENT ON TABLE sales.customers IS 'Customer directory for commerce analytics';
COMMENT ON COLUMN sales.customers.email IS 'Primary contact email';

CREATE TABLE IF NOT EXISTS sales.orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES sales.customers(customer_id),
    amount NUMERIC(10, 2) NOT NULL,
    order_date DATE NOT NULL
);
COMMENT ON TABLE sales.orders IS 'Completed customer orders';
COMMENT ON COLUMN sales.orders.order_date IS 'Partition/event date for order placement';

CREATE OR REPLACE VIEW sales.recent_orders AS
SELECT order_id, customer_id, amount, order_date
FROM sales.orders
WHERE order_date >= DATE '2026-03-01';

CREATE TABLE IF NOT EXISTS finance.invoices (
    invoice_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL,
    total_amount NUMERIC(10, 2) NOT NULL,
    issued_at DATE NOT NULL
);
COMMENT ON TABLE finance.invoices IS 'Issued billing invoices';

INSERT INTO sales.customers (customer_id, email, region) VALUES
    (1, 'alice@example.com', 'us-west'),
    (2, 'bob@example.com', 'eu-west'),
    (3, 'carol@example.com', 'us-east')
ON CONFLICT (customer_id) DO NOTHING;

INSERT INTO sales.orders (order_id, customer_id, amount, order_date) VALUES
    (101, 1, 50.00, DATE '2026-03-01'),
    (102, 1, 75.50, DATE '2026-03-02'),
    (103, 2, 120.00, DATE '2026-03-03'),
    (104, 2, 30.00, DATE '2026-03-04'),
    (105, 3, 99.00, DATE '2026-03-05')
ON CONFLICT (order_id) DO NOTHING;

INSERT INTO finance.invoices (invoice_id, order_id, total_amount, issued_at) VALUES
    (1001, 101, 50.00, DATE '2026-03-01'),
    (1002, 102, 75.50, DATE '2026-03-02'),
    (1003, 103, 120.00, DATE '2026-03-03')
ON CONFLICT (invoice_id) DO NOTHING;
