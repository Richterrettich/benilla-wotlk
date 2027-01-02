//! Whether the model of the transport under the body is in, which the settle hold waits for
//! ([`super::world_focus::release_post_snap_hold`]).

use bevy::ecs::system::SystemParam;
use bevy::prelude::*;

use benilla_session::net::NetEntity;
use benilla_world::terrain_stream::FacetMap;

use super::state::PlayerRide;
use crate::units::entities::GameObjects;

#[derive(SystemParam)]
pub(super) struct DeckModel<'w, 's> {
    map: Option<Res<'w, FacetMap>>,
    gameobjects: Option<Res<'w, GameObjects>>,
    assets: Option<Res<'w, AssetServer>>,
    objects: Query<'w, 's, &'static NetEntity>,
}

impl DeckModel<'_, '_> {
    /// Whether the deck of `ride` is still to come: its transport is in the world, the facet map
    /// does not hold its model, and the model has not failed to load.
    pub(super) fn pending(&self, ride: &PlayerRide) -> bool {
        let (Some(map), Some(gameobjects), Some(assets)) =
            (&self.map, &self.gameobjects, &self.assets)
        else {
            return false;
        };
        let Ok(net) = self.objects.get(ride.entity) else {
            return false;
        };
        !map.holds_object_model(ride.guid)
            && net
                .display_id
                .is_some_and(|d| gameobjects.model_may_arrive(d, assets))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::time::Duration;

    use benilla_assets::WmoModel;
    use benilla_formats::GameObjectCatalog;
    use benilla_movement::math::Matrix;
    use benilla_protocol::EntityKind;
    use benilla_world::terrain_stream::{FacetWmoObject, WorldLoadProgress};

    use super::*;
    use crate::player::{Player, SETTLE_TIMEOUT};
    use crate::units::entities::display::ModelHandle;

    const SHIP: u64 = 0x1fc0_0000_0000_0004;
    const DISPLAY: u32 = 3015;

    /// A login aboard a ship whose model is named `model`, the ground in at once: the app and the
    /// ship.
    fn aboard(model: &str) -> (App, Entity) {
        let mut app = App::new();
        app.add_plugins((bevy::app::TaskPoolPlugin::default(), AssetPlugin::default()))
            .init_asset::<WmoModel>()
            .insert_resource(GameObjects::of(GameObjectCatalog::from_models(
                HashMap::from([(DISPLAY, model.to_owned())]),
            )))
            .init_resource::<FacetMap>()
            .init_resource::<Time>();
        let ship = app
            .world_mut()
            .spawn(NetEntity {
                kind: EntityKind::GameObject,
                display_id: Some(DISPLAY),
                scale: 1.0,
            })
            .id();
        let (tx, ty) = {
            let wow = benilla_assets::coords::bevy_to_wow(Player::default().pos);
            benilla_formats::world_to_tile(wow[0], wow[1])
        };
        app.insert_resource(WorldLoadProgress {
            focus_tile: Some((tx as i32, ty as i32)),
            total: 1,
            focus_resident: true,
            scene_ready: true,
            ..default()
        })
        .insert_resource(Player {
            settling: true,
            settle_deadline: SETTLE_TIMEOUT,
            ride: Some(PlayerRide {
                entity: ship,
                guid: SHIP,
                local_pos: Vec3::ZERO,
                boat_yaw: 0.0,
            }),
            ..default()
        })
        .add_systems(Update, crate::player::world_focus::release_post_snap_hold);
        (app, ship)
    }

    fn step(app: &mut App, dt: f32) {
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(Duration::from_secs_f32(dt));
        app.update();
    }

    fn settling(app: &App) -> bool {
        app.world().resource::<Player>().settling
    }

    /// The map takes the ship's model in.
    fn deck_arrives(app: &mut App) {
        let mut matrix = Matrix::default();
        for i in 0..4 {
            matrix.rows[i][i] = 1.0;
        }
        let object = FacetWmoObject {
            guid: SHIP,
            part: 0,
            model: "ship.wmo".to_owned(),
            matrix,
            id: SHIP,
            hidden: false,
            solid: true,
            moved: true,
        };
        app.world_mut()
            .resource_mut::<FacetMap>()
            .set_wmo_objects(&[object], &crate::sound::footsteps::tests::hull(0));
    }

    #[test]
    fn a_login_aboard_holds_until_the_transports_model_is_in() {
        let (mut app, _) = aboard("ship.wmo");
        step(&mut app, 0.1);
        step(&mut app, 1.0);
        assert!(settling(&app), "released with no deck under the body");
        deck_arrives(&mut app);
        step(&mut app, 0.1);
        assert!(!settling(&app));
        let ride = app.world().resource::<Player>().ride.as_ref();
        assert_eq!(ride.map(|r| r.guid), Some(SHIP), "still aboard");
    }

    #[test]
    fn a_failed_load_is_an_answer() {
        let (mut app, _) = aboard("ship.wmo");
        let failed = app
            .world()
            .resource::<AssetServer>()
            .load::<WmoModel>("no-such.wmo");
        app.world_mut()
            .resource_mut::<GameObjects>()
            .set_model(DISPLAY, ModelHandle::Wmo(failed.clone()));
        while !app
            .world()
            .resource::<AssetServer>()
            .load_state(&failed)
            .is_failed()
        {
            // The load fails on a task: no time passes for the hold.
            app.world_mut().run_schedule(First);
            app.world_mut().run_schedule(PreUpdate);
            std::thread::yield_now();
        }
        step(&mut app, 0.1);
        assert!(!settling(&app));
    }

    #[test]
    fn a_display_with_no_model_and_a_transport_gone_hold_nothing() {
        let (mut app, _) = aboard("ship.wmo");
        app.insert_resource(GameObjects::of(GameObjectCatalog::default()));
        step(&mut app, 0.1);
        assert!(!settling(&app), "no model to wait for");

        let (mut app, ship) = aboard("ship.wmo");
        step(&mut app, 0.1);
        assert!(settling(&app));
        app.world_mut().despawn(ship);
        step(&mut app, 0.1);
        assert!(!settling(&app), "the transport left");
    }

    /// A ship under way keeps the stream's counts moving, which must not push the deck's budget.
    #[test]
    fn a_model_that_never_arrives_ends_at_the_stall_timeout() {
        let (mut app, _) = aboard("ship.wmo");
        for i in 0..SETTLE_TIMEOUT as usize {
            app.world_mut().resource_mut::<WorldLoadProgress>().total = 2 + i;
            step(&mut app, 1.0);
        }
        assert!(!settling(&app));
    }
}
