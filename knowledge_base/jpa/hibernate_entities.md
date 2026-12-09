# Hibernate & Spring Data JPA Entity Metadata

## OrderEntity (`orders` table)
- Primary Key: `UUID orderId`
- Relationships:
  - `@ManyToOne(fetch = FetchType.LAZY) @JoinColumn(name = "customer_id") CustomerEntity customer`
  - `@ManyToOne(fetch = FetchType.LAZY) @JoinColumn(name = "merchant_id") MerchantEntity merchant`
  - `@OneToMany(mappedBy = "order", fetch = FetchType.LAZY) List<PaymentEntity> payments`
- Named Entity Graph:
  - `@NamedEntityGraph(name = "Order.withCustomerAndPayments", attributeNodes = {@NamedAttributeNode("customer"), @NamedAttributeNode("payments")})`
- Warning:
  - Accessing `order.getPayments()` or `order.getCustomer().getEmail()` inside a loop over `List<OrderEntity>` triggers **N+1 queries** unless fetched via `JOIN FETCH`, `@EntityGraph`, or `@BatchSize(size = 50)`.
  - Never set `FetchType.EAGER` on `@OneToMany` or `@ManyToOne` collections in high-throughput repositories; it breaks pagination in memory (`HHH90003004: firstResult/maxResults specified with collection fetch`) and triggers redundant joins on every lookup.

## PaymentEntity (`payments` table)
- Primary Key: `UUID paymentId`
- Relationships:
  - `@ManyToOne(fetch = FetchType.LAZY) @JoinColumn(name = "order_id") OrderEntity order`
  - `@ManyToOne(fetch = FetchType.LAZY) @JoinColumn(name = "merchant_id") MerchantEntity merchant`
- Anti-pattern Note:
  - Using `CrudRepository.findAll()` followed by Java `.stream().filter(...)` loads the entire `payments` table into JVM heap. Always push predicates into indexed JPQL/Criteria queries or Spring Data projections.
  - Using `JOIN FETCH` together with `Pageable` on a `@OneToMany` collection forces Hibernate to load all rows and paginate in JVM memory (`HHH90003004`). Split into an ID-page query followed by an `IN (:ids)` fetch query.

## CustomerEntity (`customers` table)
- Primary Key: `UUID customerId`
- Relationships:
  - `@OneToMany(mappedBy = "customer", fetch = FetchType.LAZY) List<OrderEntity> orders`
- Indexes available: `idx_customers_region_tier (region, tier)`, `email` (unique).
- Note: Filtering on `LOWER(c.email)` without a functional index causes a sequential scan; normalize emails at write time or create an expression index.
