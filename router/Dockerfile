# syntax=docker/dockerfile:1

FROM golang:1.24-bookworm AS builder

ARG TARGETARCH

WORKDIR /src

# Download Go module dependencies first to maximize Docker layer cache reuse.
COPY go.mod go.sum ./
RUN go mod download

COPY . .

RUN CGO_ENABLED=0 GOOS=linux GOARCH=${TARGETARCH} go build \
    -trimpath \
    -ldflags="-s -w" \
    -o /out/infergrid-router \
    ./cmd/infergrid-router

FROM gcr.io/distroless/static-debian12:nonroot

COPY --from=builder /out/infergrid-router /infergrid-router

EXPOSE 8080 9090

USER nonroot:nonroot

ENTRYPOINT ["/infergrid-router"]
