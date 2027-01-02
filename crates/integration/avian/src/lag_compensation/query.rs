//! Provides a system parameter for performing spatial queries while doing lag compensation.
use core::cell::RefCell;

use super::history::{AabbEnvelopeHolder, LagCompensationHistory};
use bevy_ecs::prelude::*;
use bevy_ecs::system::SystemParam;
use lightyear_core::prelude::{LocalTimeline, Tick};
use lightyear_interpolation::plugin::InterpolationDelay;
use lightyear_link::prelude::Server;
#[allow(unused_imports)]
use tracing::{debug, error, info};
#[cfg(all(feature = "2d", not(feature = "3d")))]
use {
    avian2d::{math::*, parry, prelude::*},
    bevy_math::{Dir2 as Dir, Rot2 as Rot},
};
#[cfg(all(feature = "3d", not(feature = "2d")))]
use {
    avian3d::{math::*, parry, prelude::*},
    bevy_math::{Dir3 as Dir, Quat as Rot},
};

/// Historical collider pose sampled for one lag-compensated query time.
///
/// This is useful for diagnostics even when a spatial query misses: a server
/// can draw the exact collider pose that its narrow phase would have tested.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LagCompensationSample {
    /// The first history tick used to interpolate the collider pose.
    pub interpolation_tick: Tick,
    /// The interpolation fraction between `interpolation_tick` and the next
    /// history tick.
    pub interpolation_overstep: f32,
    /// The collider position used by the narrow-phase query.
    pub position: Position,
    /// The collider rotation used by the narrow-phase query.
    pub rotation: Rotation,
}

/// A lag-compensated ray hit together with the historical pose used for the
/// narrow-phase collision test.
///
/// The regular [`RayHitData`] identifies what was hit and where along the ray
/// it was hit. The additional fields make the rewind observable: debug tools
/// can draw the collider at the exact interpolated pose that produced the hit
/// instead of guessing from the current server transform.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LagCompensationRayHit {
    /// The result of testing the ray against the historical collider.
    pub hit: RayHitData,
    /// The first history tick used to interpolate the collider pose.
    pub interpolation_tick: Tick,
    /// The interpolation fraction between `interpolation_tick` and the next
    /// history tick.
    pub interpolation_overstep: f32,
    /// The collider position used by the narrow-phase query.
    pub position: Position,
    /// The collider rotation used by the narrow-phase query.
    pub rotation: Rotation,
}

/// A lag-compensated shape hit together with the historical pose used for the
/// narrow-phase collision test.
///
/// This is the equivalent of [`LagCompensationRayHit`] for shape casts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LagCompensationShapeHit {
    /// The result of testing the cast shape against the historical collider.
    pub hit: ShapeHitData,
    /// The first history tick used to interpolate the collider pose.
    pub interpolation_tick: Tick,
    /// The interpolation fraction between `interpolation_tick` and the next
    /// history tick.
    pub interpolation_overstep: f32,
    /// The collider position used by the narrow-phase query.
    pub position: Position,
    /// The collider rotation used by the narrow-phase query.
    pub rotation: Rotation,
}

/// A system parameter for performing [spatial queries](spatial_query) while doing
/// lag compensation.
///
/// Systems using this parameter should run after the [`LagCompensationSet::UpdateHistory`](super::history::LagCompensationSystems) set.
#[derive(SystemParam)]
pub struct LagCompensationSpatialQuery<'w, 's> {
    pub timeline: Res<'w, LocalTimeline>,
    server: Single<'w, 's, (), With<Server>>,
    spatial_query: SpatialQuery<'w, 's>,
    parent_query: Query<
        'w,
        's,
        (
            &'static Collider,
            &'static CollisionLayers,
            &'static LagCompensationHistory,
        ),
    >,
    child_query: Query<'w, 's, &'static ChildOf, With<AabbEnvelopeHolder>>,
}

impl LagCompensationSpatialQuery<'_, '_> {
    /// Sample one collider at the same historical time used by lag-compensated
    /// spatial queries.
    ///
    /// Unlike the `*_with_sample` query methods, this also returns a pose when
    /// no ray or shape intersects the collider. It is primarily useful for
    /// diagnostics that need to explain a miss.
    pub fn sample_collider(
        &self,
        interpolation_delay: InterpolationDelay,
        entity: Entity,
    ) -> Option<LagCompensationSample> {
        let (_, _, history) = self.parent_query.get(entity).ok()?;
        sample_history(history, interpolation_delay, self.timeline.tick(), false)
    }

    /// Similar to [`SpatialQuery::cast_ray`], but does lag compensation by
    /// using the history buffer of the entity.
    pub fn cast_ray(
        &self,
        interpolation_delay: InterpolationDelay,
        origin: RVector,
        direction: Dir,
        max_distance: f32,
        solid: bool,
        filter: &mut SpatialQueryFilter,
    ) -> Option<RayHitData> {
        self.cast_ray_with_sample(
            interpolation_delay,
            origin,
            direction,
            max_distance,
            solid,
            filter,
        )
        .map(|result| result.hit)
    }

    /// Like [`Self::cast_ray`], but also returns the exact historical collider
    /// pose used for the successful narrow-phase test.
    pub fn cast_ray_with_sample(
        &self,
        interpolation_delay: InterpolationDelay,
        origin: RVector,
        direction: Dir,
        max_distance: f32,
        solid: bool,
        filter: &mut SpatialQueryFilter,
    ) -> Option<LagCompensationRayHit> {
        self.cast_ray_predicate_with_sample(
            interpolation_delay,
            origin,
            direction,
            max_distance,
            solid,
            &|_| true,
            filter,
        )
    }

    /// Similar to [`SpatialQuery::cast_ray_predicate`], but does lag compensation by
    /// using the history buffer of the entity.
    #[allow(clippy::too_many_arguments)]
    pub fn cast_ray_predicate(
        &self,
        interpolation_delay: InterpolationDelay,
        origin: RVector,
        direction: Dir,
        max_distance: f32,
        solid: bool,
        predicate: &dyn Fn(Entity) -> bool,
        filter: &mut SpatialQueryFilter,
    ) -> Option<RayHitData> {
        self.cast_ray_predicate_with_sample(
            interpolation_delay,
            origin,
            direction,
            max_distance,
            solid,
            predicate,
            filter,
        )
        .map(|result| result.hit)
    }

    /// Like [`Self::cast_ray_predicate`], but also returns the exact historical
    /// collider pose used for the successful narrow-phase test.
    #[allow(clippy::too_many_arguments)]
    pub fn cast_ray_predicate_with_sample(
        &self,
        interpolation_delay: InterpolationDelay,
        origin: RVector,
        direction: Dir,
        max_distance: f32,
        solid: bool,
        predicate: &dyn Fn(Entity) -> bool,
        filter: &mut SpatialQueryFilter,
    ) -> Option<LagCompensationRayHit> {
        // 1): check if the ray hits the aabb envelope
        let tick = self.timeline.tick();
        // nearest hit with a collider from the history
        // we use interior mutability because the predicate must be a `dyn Fn`
        let nearest_hit: RefCell<Option<LagCompensationRayHit>> = RefCell::new(None);
        self.spatial_query.cast_ray_predicate(
            origin,
            direction,
            max_distance,
            solid,
            // TODO: the user could have excluded the Parent entity from the filter, which would do nothing
            //  since we are checking collisions with the child!
            filter,
            &|child| {
                // 2) there is a hit! Check if we hit the collider from the history
                //
                // Always return false: otherwise avian shortens the ray to the distance of the aabb
                // envelope, which can be nearer than the collider from the history. That would hide
                // the targets in between.
                let Some((parent, collider, sample)) =
                    self.sample_target(child, interpolation_delay, filter)
                else {
                    return false;
                };

                #[cfg(all(feature = "2d", not(feature = "3d")))]
                let dir = direction.as_vec2();
                #[cfg(all(feature = "3d", not(feature = "2d")))]
                let dir = direction.as_vec3();

                if let Some((distance, normal)) = collider.cast_ray(
                    sample.position.0,
                    sample.rotation,
                    origin,
                    dir,
                    max_distance,
                    solid,
                ) {
                    // the envelopes are not visited in the order of the exact hits
                    if nearest_hit
                        .borrow()
                        .is_some_and(|nearest| nearest.hit.distance <= distance)
                    {
                        return false;
                    }
                    if !predicate(parent) {
                        return false;
                    }
                    debug!(
                        ?tick,
                        interpolation_tick = ?sample.interpolation_tick,
                        interpolation_overstep = ?sample.interpolation_overstep,
                        interpolated_position = ?sample.position,
                        ?parent,
                        "LagCompensation RayHit!"
                    );
                    *nearest_hit.borrow_mut() = Some(LagCompensationRayHit {
                        hit: RayHitData {
                            entity: parent,
                            distance,
                            normal,
                        },
                        interpolation_tick: sample.interpolation_tick,
                        interpolation_overstep: sample.interpolation_overstep,
                        position: sample.position,
                        rotation: sample.rotation,
                    });
                }
                false
            },
        );
        nearest_hit.into_inner()
    }

    /// Similar to [`SpatialQuery::cast_shape`], but does lag compensation by
    /// using the history buffer of the entity.
    #[allow(clippy::too_many_arguments)]
    pub fn cast_shape(
        &self,
        interpolation_delay: InterpolationDelay,
        shape: &Collider,
        origin: RVector,
        shape_rotation: impl Into<Rot>,
        direction: Dir,
        config: &ShapeCastConfig,
        filter: &SpatialQueryFilter,
    ) -> Option<ShapeHitData> {
        self.cast_shape_with_sample(
            interpolation_delay,
            shape,
            origin,
            shape_rotation,
            direction,
            config,
            filter,
        )
        .map(|result| result.hit)
    }

    /// Like [`Self::cast_shape`], but also returns the exact historical collider
    /// pose used for the successful narrow-phase test.
    #[allow(clippy::too_many_arguments)]
    pub fn cast_shape_with_sample(
        &self,
        interpolation_delay: InterpolationDelay,
        shape: &Collider,
        origin: RVector,
        shape_rotation: impl Into<Rot>,
        direction: Dir,
        config: &ShapeCastConfig,
        filter: &SpatialQueryFilter,
    ) -> Option<LagCompensationShapeHit> {
        self.cast_shape_predicate_with_sample(
            interpolation_delay,
            shape,
            origin,
            shape_rotation,
            direction,
            config,
            &|_| true,
            filter,
        )
    }

    /// Similar to [`SpatialQuery::cast_shape_predicate`], but does lag compensation by
    /// using the history buffer of the entity.
    #[allow(clippy::too_many_arguments)]
    pub fn cast_shape_predicate(
        &self,
        interpolation_delay: InterpolationDelay,
        shape: &Collider,
        origin: RVector,
        shape_rotation: impl Into<Rot>,
        direction: Dir,
        config: &ShapeCastConfig,
        predicate: &dyn Fn(Entity) -> bool,
        filter: &SpatialQueryFilter,
    ) -> Option<ShapeHitData> {
        self.cast_shape_predicate_with_sample(
            interpolation_delay,
            shape,
            origin,
            shape_rotation,
            direction,
            config,
            predicate,
            filter,
        )
        .map(|result| result.hit)
    }

    /// Like [`Self::cast_shape_predicate`], but also returns the exact historical
    /// collider pose used for the successful narrow-phase test.
    #[allow(clippy::too_many_arguments)]
    pub fn cast_shape_predicate_with_sample(
        &self,
        interpolation_delay: InterpolationDelay,
        shape: &Collider,
        origin: RVector,
        shape_rotation: impl Into<Rot>,
        direction: Dir,
        config: &ShapeCastConfig,
        predicate: &dyn Fn(Entity) -> bool,
        filter: &SpatialQueryFilter,
    ) -> Option<LagCompensationShapeHit> {
        let shape_rotation = shape_rotation.into();
        let nearest_hit: RefCell<Option<LagCompensationShapeHit>> = RefCell::new(None);
        // 1): check if the shape hits the aabb envelope
        self.spatial_query.cast_shape_predicate(
            shape,
            origin,
            shape_rotation,
            direction,
            config,
            filter,
            &|child| {
                // 2) there is a hit! Check if we hit the collider from the history
                //
                // Always return false, for the same reason as in `cast_ray_predicate_with_sample`
                let Some((parent, collider, sample)) =
                    self.sample_target(child, interpolation_delay, filter)
                else {
                    return false;
                };
                let Some(hit) = cast_shape_at_sample(
                    parent,
                    collider,
                    &sample,
                    shape,
                    origin,
                    shape_rotation,
                    direction,
                    config,
                ) else {
                    return false;
                };
                // the envelopes are not visited in the order of the exact hits
                if nearest_hit
                    .borrow()
                    .is_some_and(|nearest| nearest.hit.distance <= hit.distance)
                {
                    return false;
                }
                if !predicate(parent) {
                    return false;
                }
                debug!(
                    interpolation_tick = ?sample.interpolation_tick,
                    interpolation_overstep = ?sample.interpolation_overstep,
                    interpolated_position = ?sample.position,
                    ?parent,
                    "LagCompensation ShapeHit!"
                );
                *nearest_hit.borrow_mut() = Some(LagCompensationShapeHit {
                    hit,
                    interpolation_tick: sample.interpolation_tick,
                    interpolation_overstep: sample.interpolation_overstep,
                    position: sample.position,
                    rotation: sample.rotation,
                });
                false
            },
        );
        nearest_hit.into_inner()
    }

    /// Find the target that owns an aabb envelope hit in the broad phase, and sample its collider
    /// at the historical time of the query.
    ///
    /// Returns `None` if the entity is not an aabb envelope, or if its target is excluded by the
    /// filter or has no history for that time.
    fn sample_target(
        &self,
        envelope: Entity,
        interpolation_delay: InterpolationDelay,
        filter: &SpatialQueryFilter,
    ) -> Option<(Entity, &Collider, LagCompensationSample)> {
        // we cannot rely directly on the CollisionLayers to filter contacts with aabb envelopes
        // because CollisionLayers only encodes OR conditions, not AND
        let parent = self.child_query.get(envelope).ok()?.parent();
        debug!(?parent, ?filter, "Broadphase hit with {envelope:?}");
        let (collider, collision_layers, history) = self
            .parent_query
            .get(parent)
            .expect("the parent must have a history");
        // the collisions are done with the lag compensation collider; make sure that the parent is not excluded
        if !filter.test(parent, *collision_layers) {
            debug!(
                "Collider entity {parent:?} with layers {collision_layers:?} excluded because of filter"
            );
            return None;
        }
        let sample = sample_history(history, interpolation_delay, self.timeline.tick(), true)?;
        Some((parent, collider, sample))
    }
}

/// Cast a shape against a single collider placed at its historical pose.
///
/// Avian only does this for colliders at their current pose, so this is the same narrow phase as in
/// [`SpatialQuery::cast_shape_predicate`].
#[allow(clippy::too_many_arguments)]
fn cast_shape_at_sample(
    entity: Entity,
    collider: &Collider,
    sample: &LagCompensationSample,
    shape: &Collider,
    origin: RVector,
    shape_rotation: Rot,
    direction: Dir,
    config: &ShapeCastConfig,
) -> Option<ShapeHitData> {
    let collider_pose = make_pose(sample.position.0, sample.rotation.into());
    let shape_pose = make_pose(origin, shape_rotation);
    let hit = parry::query::cast_shapes(
        &collider_pose,
        RVector::ZERO,
        collider.shape_scaled().as_ref(),
        &shape_pose,
        direction.real(),
        shape.shape_scaled().as_ref(),
        parry::query::ShapeCastOptions {
            max_time_of_impact: config.max_distance.real(),
            target_distance: config.target_distance.real(),
            stop_at_penetration: !config.ignore_origin_penetration,
            compute_impact_geometry_on_penetration: config.compute_contact_on_penetration,
        },
    )
    // like avian, ignore the shapes that parry cannot cast
    .ok()??;
    let distance = hit.time_of_impact.f32();
    Some(ShapeHitData {
        entity,
        distance,
        point1: collider_pose * hit.witness1,
        point2: shape_pose * hit.witness2 + (direction * distance).real(),
        normal1: (collider_pose.rotation * hit.normal1).f32(),
        normal2: (shape_pose.rotation * hit.normal2).f32(),
    })
}

#[cfg(all(feature = "2d", not(feature = "3d")))]
fn make_pose(position: RVector, rotation: Rot) -> parry::math::Pose2 {
    parry::math::Pose2::from_parts(
        position,
        parry::math::Rot2::from_cos_sin_unchecked(rotation.cos.real(), rotation.sin.real()),
    )
}

#[cfg(all(feature = "3d", not(feature = "2d")))]
fn make_pose(position: RVector, rotation: Rot) -> parry::math::Pose3 {
    parry::math::Pose3::from_parts(position, rotation.real())
}

fn sample_history(
    history: &LagCompensationHistory,
    interpolation_delay: InterpolationDelay,
    current_tick: Tick,
    log_missing_history: bool,
) -> Option<LagCompensationSample> {
    let (interpolation_tick, interpolation_overstep) =
        interpolation_delay.tick_and_overstep(current_tick);

    // The start corresponds to `interpolation_tick`; the query interpolates
    // toward the immediately following history sample.
    let Some((source_idx, (_, (start_position, start_rotation, _)))) = history
        .into_iter()
        .enumerate()
        .find(|(_, (history_tick, _))| *history_tick == interpolation_tick)
    else {
        let oldest_tick = history.oldest().map(|(tick, _)| *tick);
        let recent_tick = history.most_recent().map(|(tick, _)| *tick);
        if log_missing_history {
            error!(
                ?oldest_tick,
                ?recent_tick,
                ?interpolation_tick,
                "Could not find history tick matching interpolation_tick"
            );
        }
        return None;
    };
    let Some((_, (target_position, target_rotation, _))) = history.into_iter().nth(source_idx + 1)
    else {
        if log_missing_history {
            debug!(
                ?interpolation_tick,
                ?source_idx,
                "Could not find history tick after interpolation_tick"
            );
        }
        return None;
    };

    // The collider shape is assumed to be stable; only its pose is sampled.
    let position = start_position.lerp(**target_position, Real::from(interpolation_overstep));
    let rotation = start_rotation.slerp(*target_rotation, interpolation_overstep);
    Some(LagCompensationSample {
        interpolation_tick,
        interpolation_overstep,
        position: Position(position),
        rotation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lag_compensation::history::{LagCompensationPlugin, LagCompensationSystems};
    use crate::plugin::LightyearAvianPlugin;
    use bevy_app::{App, FixedPostUpdate, PluginGroup};
    use bevy_time::TimeUpdateStrategy::FixedTimesteps;
    use core::time::Duration;
    use lightyear_core::plugin::CorePlugins;
    use lightyear_core::time::TickDelta;

    const RADIUS: f32 = 0.5;

    /// The part of a ray or shape hit that the tests compare.
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Hit {
        entity: Entity,
        distance: f32,
        /// Historical position of the collider that was hit.
        position: Position,
    }

    /// A cast from the origin along +X, one tick in the past.
    type Cast = fn(&LagCompensationSpatialQuery, &mut SpatialQueryFilter) -> Option<Hit>;

    fn cast_ray(
        query: &LagCompensationSpatialQuery,
        filter: &mut SpatialQueryFilter,
    ) -> Option<Hit> {
        query
            .cast_ray_with_sample(ticks_ago(1), RVector::ZERO, Dir::X, 100.0, true, filter)
            .map(|result| Hit {
                entity: result.hit.entity,
                distance: result.hit.distance,
                position: result.position,
            })
    }

    fn cast_shape(
        query: &LagCompensationSpatialQuery,
        filter: &mut SpatialQueryFilter,
    ) -> Option<Hit> {
        query
            .cast_shape_with_sample(
                ticks_ago(1),
                &ball(),
                RVector::ZERO,
                Rot::IDENTITY,
                Dir::X,
                &ShapeCastConfig::from_max_distance(100.0),
                filter,
            )
            .map(|result| Hit {
                entity: result.hit.entity,
                distance: result.hit.distance,
                position: result.position,
            })
    }

    fn server_app() -> App {
        let mut app = App::new();
        app.add_plugins((
            bevy_app::TaskPoolPlugin::default(),
            bevy_time::TimePlugin,
            bevy_transform::TransformPlugin,
            CorePlugins {
                tick_duration: Duration::from_micros(15_625),
            },
            PhysicsPlugins::default()
                .build()
                .disable::<PhysicsTransformPlugin>()
                .disable::<PhysicsInterpolationPlugin>(),
            LightyearAvianPlugin {
                register_physics_components: false,
                ..Default::default()
            },
            LagCompensationPlugin,
        ));
        app.insert_resource(Gravity::ZERO);
        app.insert_resource(FixedTimesteps(1));
        app.world_mut().spawn(Server);
        app.finish();
        app.cleanup();
        app
    }

    fn ticks_ago(ticks: i32) -> InterpolationDelay {
        InterpolationDelay {
            delay: TickDelta::from(ticks).into(),
        }
    }

    fn at(x: f32, y: f32) -> RVector {
        RVector::X * Real::from(x) + RVector::Y * Real::from(y)
    }

    /// Rotation in the XY plane.
    fn rotated(radians: f32) -> Rot {
        #[cfg(all(feature = "2d", not(feature = "3d")))]
        return Rot::radians(radians);
        #[cfg(all(feature = "3d", not(feature = "2d")))]
        return Rot::from_rotation_z(radians);
    }

    fn ball() -> Collider {
        #[cfg(all(feature = "2d", not(feature = "3d")))]
        return Collider::circle(RADIUS);
        #[cfg(all(feature = "3d", not(feature = "2d")))]
        return Collider::sphere(RADIUS);
    }

    fn cube() -> Collider {
        #[cfg(all(feature = "2d", not(feature = "3d")))]
        return Collider::rectangle(1.0, 1.0);
        #[cfg(all(feature = "3d", not(feature = "2d")))]
        return Collider::cuboid(1.0, 1.0, 1.0);
    }

    /// Spawn a lag-compensated target that spatial queries can hit, but that never collides.
    fn spawn_target(
        app: &mut App,
        body: RigidBody,
        collider: Collider,
        position: RVector,
        rotation: Rot,
    ) -> Entity {
        app.world_mut()
            .spawn((
                body,
                collider,
                CollisionLayers::new(LayerMask::DEFAULT, LayerMask::NONE),
                Position(position),
                Rotation::from(rotation),
                LagCompensationHistory::default(),
            ))
            .id()
    }

    fn update(app: &mut App, ticks: usize) {
        for _ in 0..ticks {
            app.update();
        }
    }

    /// Run a tick, and return the result of `cast` in the system set where users do their queries.
    fn cast_next_tick<T: Send + Sync + 'static>(
        app: &mut App,
        cast: impl Fn(&LagCompensationSpatialQuery) -> T + Send + Sync + 'static,
    ) -> T {
        #[derive(Resource)]
        struct Output<T>(T);

        app.add_systems(
            FixedPostUpdate,
            (move |query: LagCompensationSpatialQuery, mut commands: Commands| {
                commands.insert_resource(Output(cast(&query)));
            })
            .in_set(LagCompensationSystems::Collisions)
            .after(PhysicsSystems::StepSimulation),
        );
        app.update();
        app.world_mut()
            .remove_resource::<Output<T>>()
            .expect("the fixed schedule should run")
            .0
    }

    /// `mover` goes from in front of `near` to behind it. Its envelope then starts in front of
    /// `near`, but the collider that the cast is tested against is behind it: `near` must be hit.
    fn check_nearest_collider_is_hit(near_body: RigidBody, mover_body: RigidBody, cast: Cast) {
        let mut app = server_app();
        let near = spawn_target(&mut app, near_body, ball(), at(6.0, 0.0), Rot::IDENTITY);
        let mover = spawn_target(&mut app, mover_body, ball(), at(4.0, 0.0), Rot::IDENTITY);
        update(&mut app, 3);
        app.world_mut().get_mut::<Position>(mover).unwrap().0 = at(8.0, 0.0);
        update(&mut app, 2);

        let [near_hit, mover_hit, hit] = cast_next_tick(&mut app, move |query| {
            [Some(mover), Some(near), None].map(|excluded| {
                let mut filter = SpatialQueryFilter::default().with_excluded_entities(excluded);
                cast(query, &mut filter)
            })
        });

        // Each target can be hit on its own, and the collider of `near` is the nearest one.
        let near_hit = near_hit.expect("`near` should be hit");
        assert_eq!(near_hit.entity, near);
        assert_eq!(near_hit.position.0, at(6.0, 0.0));
        let mover_hit = mover_hit.expect("`mover` should be hit");
        assert_eq!(mover_hit.entity, mover);
        assert_eq!(mover_hit.position.0, at(8.0, 0.0));
        assert!(near_hit.distance < mover_hit.distance);

        assert_eq!(hit, Some(near_hit), "the nearest target must be hit");
    }

    // The body types decide which target is visited first: avian traverses the collider tree of
    // dynamic bodies before the one of kinematic bodies.

    /// `mover` is visited first: its envelope must not shorten the ray, which would hide `near`.
    #[test]
    fn nearer_envelope_does_not_hide_nearer_collider() {
        check_nearest_collider_is_hit(RigidBody::Kinematic, RigidBody::Dynamic, cast_ray);
    }

    /// `near` is visited first: the farther hit on `mover` must not replace it.
    #[test]
    fn farther_hit_does_not_replace_nearer_hit() {
        check_nearest_collider_is_hit(RigidBody::Dynamic, RigidBody::Kinematic, cast_ray);
    }

    /// Same as [`nearer_envelope_does_not_hide_nearer_collider`], for shape casts.
    #[test]
    fn nearer_envelope_does_not_hide_nearer_collider_from_shape() {
        check_nearest_collider_is_hit(RigidBody::Kinematic, RigidBody::Dynamic, cast_shape);
    }

    /// Same as [`farther_hit_does_not_replace_nearer_hit`], for shape casts.
    #[test]
    fn farther_shape_hit_does_not_replace_nearer_hit() {
        check_nearest_collider_is_hit(RigidBody::Dynamic, RigidBody::Kinematic, cast_shape);
    }

    /// A target that the predicate rejects must not hide the ones behind it.
    #[test]
    fn target_behind_rejected_target_is_hit() {
        let mut app = server_app();
        let [near, far] = [4.0, 6.0].map(|x| {
            spawn_target(
                &mut app,
                RigidBody::Kinematic,
                ball(),
                at(x, 0.0),
                Rot::IDENTITY,
            )
        });
        update(&mut app, 3);

        let results = cast_next_tick(&mut app, move |query| {
            let cast = |predicate: &dyn Fn(Entity) -> bool| {
                let mut filter = SpatialQueryFilter::default();
                let ray_hit = query.cast_ray_predicate(
                    ticks_ago(1),
                    RVector::ZERO,
                    Dir::X,
                    100.0,
                    true,
                    predicate,
                    &mut filter,
                );
                let shape_hit = query.cast_shape_predicate(
                    ticks_ago(1),
                    &ball(),
                    RVector::ZERO,
                    Rot::IDENTITY,
                    Dir::X,
                    &ShapeCastConfig::from_max_distance(100.0),
                    predicate,
                    &filter,
                );
                (
                    ray_hit.map(|hit| hit.entity),
                    shape_hit.map(|hit| hit.entity),
                )
            };
            [
                cast(&|_| true),
                cast(&|entity| entity != near),
                cast(&|_| false),
            ]
        });

        assert_eq!(
            results,
            [
                (Some(near), Some(near)),
                (Some(far), Some(far)),
                (None, None)
            ]
        );
    }

    /// The pose of a target that does not move is the same in the past, so a lag-compensated cast
    /// must give the same result as avian.
    #[test]
    fn cast_shape_matches_avian_for_stationary_target() {
        let mut app = server_app();
        let target = spawn_target(
            &mut app,
            RigidBody::Kinematic,
            cube(),
            at(6.0, 0.0),
            rotated(0.3),
        );
        update(&mut app, 3);

        let far = ShapeCastConfig::from_max_distance(100.0);
        // (description, origin, direction, config, whether the target is hit)
        let cases = [
            ("head-on", at(0.0, 0.0), Dir::X, far.clone(), true),
            ("off-center", at(0.0, 0.7), Dir::X, far.clone(), true),
            ("along y", at(6.2, -5.0), Dir::Y, far.clone(), true),
            (
                "wrong direction",
                at(0.0, 0.0),
                Dir::NEG_X,
                far.clone(),
                false,
            ),
            ("passes beside", at(0.0, 2.0), Dir::X, far.clone(), false),
            (
                "passes beside, within the target distance",
                at(0.0, 2.0),
                Dir::X,
                far.clone().with_target_distance(1.0),
                true,
            ),
            (
                "too far",
                at(0.0, 0.0),
                Dir::X,
                ShapeCastConfig::from_max_distance(3.0),
                false,
            ),
            ("starts inside", at(5.8, 0.1), Dir::X, far.clone(), true),
            (
                "starts inside, without contact",
                at(5.8, 0.1),
                Dir::X,
                ShapeCastConfig {
                    compute_contact_on_penetration: false,
                    ..far.clone()
                },
                true,
            ),
            (
                "starts inside and leaves, ignoring it",
                at(5.3, 0.1),
                Dir::NEG_X,
                ShapeCastConfig {
                    ignore_origin_penetration: true,
                    ..far
                },
                false,
            ),
        ];
        let results = cast_next_tick(&mut app, move |query| {
            cases
                .clone()
                .map(|(case, origin, direction, config, is_hit)| {
                    let shape = Collider::capsule(0.2, 1.0);
                    let filter = SpatialQueryFilter::default();
                    let rotation = rotated(0.5);
                    let hit = query.cast_shape(
                        ticks_ago(1),
                        &shape,
                        origin,
                        rotation,
                        direction,
                        &config,
                        &filter,
                    );
                    let avian_hit = query.spatial_query.cast_shape_predicate(
                        &shape,
                        origin,
                        rotation,
                        direction,
                        &config,
                        &filter,
                        // not the envelope
                        &|entity| entity == target,
                    );
                    (case, hit, avian_hit, is_hit)
                })
        });
        for (case, hit, avian_hit, is_hit) in results {
            assert_eq!(avian_hit.is_some(), is_hit, "{case}");
            assert_eq!(hit, avian_hit, "{case}");
        }
    }

    /// A projectile is swept over a short distance every tick. It can start inside the envelope of
    /// a target, and must hit that target where it was at the time of the query.
    #[test]
    fn cast_shape_hits_target_at_its_past_position() {
        let mut app = server_app();
        let target = spawn_target(
            &mut app,
            RigidBody::Kinematic,
            ball(),
            at(4.0, 0.0),
            Rot::IDENTITY,
        );
        update(&mut app, 5);
        // The projectile is now between the current and the past position of the target.
        app.world_mut().get_mut::<Position>(target).unwrap().0 = at(-4.0, 0.0);
        update(&mut app, 1);

        let (past, too_short, present, ray) = cast_next_tick(&mut app, |query| {
            // Too far from the center line for a ray, but not for a ball.
            let origin = at(2.5, 0.8);
            let cast = |delay, max_distance| {
                query.cast_shape_with_sample(
                    delay,
                    &ball(),
                    origin,
                    Rot::IDENTITY,
                    Dir::X,
                    &ShapeCastConfig::from_max_distance(max_distance),
                    &SpatialQueryFilter::default(),
                )
            };
            let ray = query.cast_ray(
                ticks_ago(3),
                origin,
                Dir::X,
                100.0,
                true,
                &mut SpatialQueryFilter::default(),
            );
            (
                cast(ticks_ago(3), 1.0),
                cast(ticks_ago(3), 0.8),
                cast(ticks_ago(1), 1.0),
                ray,
            )
        });

        let past = past.expect("the target was in front of the projectile");
        assert_eq!(past.hit.entity, target);
        assert_eq!(past.position.0, at(4.0, 0.0));
        // The balls touch when their centers are 1.0 apart: at x = 4.0 - 0.6.
        assert!((past.hit.distance - 0.9).abs() < 1e-3, "{past:?}");
        // The projectile is inside the envelope, but it does not reach the collider.
        assert_eq!(too_short, None);
        assert_eq!(present, None);
        assert_eq!(ray, None);
    }
}
