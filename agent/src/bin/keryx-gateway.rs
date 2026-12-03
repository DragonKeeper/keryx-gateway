#[tokio::main]
async fn main() -> anyhow::Result<()> {
    keryx_agent::run_gateway().await
}
