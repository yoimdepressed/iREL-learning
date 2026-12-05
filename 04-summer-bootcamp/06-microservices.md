# Microservices

A quick systems-design session. Fun line from the seniors: microservices are
the "*second* best thing to tell VCs" 😄

## What they are

Instead of one big app (a monolith), you split it into small independent
services. Each does one job, owns its own data, and talks to the others over
the network (APIs or queues). Each can be deployed, scaled and fixed separately.

## Scaling

- **Vertical scaling (scale up):** give one machine more CPU, RAM or GPU. It's
  simple, but there's a ceiling and a single point of failure.
- **Horizontal scaling (scale out):** add more machines or instances behind a
  load balancer. No real ceiling, but the app has to be built for it, and
  that's where microservices help.

## High cohesion, low coupling

- **High cohesion:** everything inside one service belongs together (one
  clear responsibility).
- **Low coupling:** services depend on each other as little as possible, so
  changing one doesn't break the rest.

## How many microservices?

The two hardest questions: **how micro is "micro"**, and **how many should
you have**?

Too many and you get a "distributed monolith": endless network calls, latency,
complicated deployments, debugging across ten services, and data scattered
everywhere. Too few and you're back to a monolith. A good rule is to split
along real business boundaries (things that change for different reasons),
not just because you can.

## Sagas (transactions across services)

Without one shared database you can't do a normal transaction across services.
A **saga** is a chain of local transactions, where each step has a
**compensating action** to undo it if a later step fails (e.g. "refund
payment" undoes "charge payment").

- **Choreography-based:** no boss. Each service listens for events and reacts
  ("order created" → payment service charges → "payment done" → shipping
  starts). Loosely coupled, but the overall flow is hard to see and debug.
- **Orchestration-based:** a central **orchestrator** tells each service what
  to do next and handles the failures. Easier to follow and control, but the
  orchestrator is an extra component and can become a bottleneck.

## Draining

**Draining** a node or instance means taking it out of service gracefully: no
new work gets sent to it, the current work finishes, and then it's
unavailable for maintenance. (Same word on the cluster: a SLURM node in
`drain` state won't take new jobs. See the [ADA notes](07-ada-cluster.md).)
