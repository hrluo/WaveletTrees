

library(ggplot2)
library(tidyr)
library(dplyr)
library(patchwork)

pp_vec <- c(0.08, 0.1, 0.2, 0.25, 0.3)
gbr_met <- lapply(pp_vec, \(pp) {
    lapply(c("BH", "UH"), \(method) {
        fn <- glue::glue("gbr_{method}_noisecoeff1.0_lr0.1_prune{pp}.csv")
        # if (pp == 0) {
        #     fn <- glue::glue("gbr_{method}_prune0.0.csv")
        # }
        # print(fn)
        if (file.exists(fn)) {
            df <- readr::read_csv(fn)
            df$method <- method
            df$prune <- pp
            df$ntree <- 1:nrow(df)
            return(df)
        }
        
    }) |> purrr::reduce(rbind)
}) |> purrr::reduce(rbind)

single_met <- lapply(c("BH", "UH"), \(method) {
    fn <- glue::glue("single_{method}_noisecoeff1.0.csv")
    if (file.exists(fn)) {
        df <- readr::read_csv(fn)
        df$method <- method
        return(df)
    }
}) |> purrr::reduce(rbind)
single_met



GetPlotSingle <- function(mm="BH") {
    
    pp_single_mse_BH <- single_met |> 
        filter(method==mm) |> 
        filter(`Prune threshold scalar` <=0.5) |>
        # mutate(`Prune threshold scalar` = as.factor(`Prune threshold scalar`)) |> 
        ggplot(aes(`Prune threshold scalar`, `Test MSE`)) + 
        # geom_text(aes(label=substr(method, 1, 1))) + 
        geom_line() +
        scale_x_continuous(limits = c(0.15, NA)) +
        scale_y_continuous(limits = c(0.0106, 0.0185), breaks=seq(0, 1, by=0.002)) + 
        theme_bw() +
        labs(title=mm, subtitle="Single tree", x="b")
    pp_single_mse_BH
    
}

GetPlotGBR <- function(mm="BH") {
    
    pp_gbr_mse_BH <- gbr_met |>
        filter(method==mm) |> 
        mutate(b = as.factor(prune)) |> 
        ggplot(aes(ntree, `Test MSE`, color = b)) +
        geom_line(aes(linetype=b)) +
        labs(title=mm, subtitle="Gradient Boost", y=NULL, x="number of learners") +
        # labs(title=mm, subtitle="Gradient Boost", y="Test MSE", x="number of learners") +
        scale_x_continuous(limits = c(0, 80)) +
        scale_y_continuous(limits = c(0.0106, 0.0185), breaks=seq(0, 1, by=0.002)) +
        theme_bw() +
        theme(legend.position = "right", axis.text.y=element_blank())
    pp_gbr_mse_BH
}

pp_tot <- GetPlotSingle("BH") + GetPlotGBR("BH") + GetPlotSingle("UH") +  GetPlotGBR("UH") + plot_layout(nrow=1)
pp_tot
ggsave("mse_all_astronaut512_condensed.png", pp_tot, width = 9, height = 2.5)



pp_gbr_mse <- gbr_met |>
    mutate(prune = as.factor(prune)) |> 
    ggplot(aes(ntree, `Test MSE`, color = prune)) +
    geom_line() +
    labs(subtitle="Gradient Boost", y=NULL, x="number of learners") +
    # labs(title=mm, subtitle="Gradient Boost", y="Test MSE", x="number of learners") +
    scale_y_continuous(limits = c(0.01, 0.02), breaks=seq(0, 1, by=0.002)) +
    facet_wrap(~method) +
    theme_bw() +
    theme(legend.position = "right")
ggplotly(pp_gbr_mse)
